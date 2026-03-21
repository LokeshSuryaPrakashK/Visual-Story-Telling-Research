import math
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler
from tqdm import tqdm

from utils import FlickrDataset, ValSubset, collate_fn, build_val_transform
from model import CaptionModel

from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score


# ───────────────────────────────────────────────────────────────
def build_lr_lambda(warmup_epochs, total_epochs):
    def fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        p = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * p))
    return fn

def get_sampling_ratio(epoch, start=10, end=40, max_r=0.25):
    if epoch < start:
        return 0.0
    return min(max_r, max_r * (epoch - start) / max(end - start, 1))

def get_no_decay_params(named_params):
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay

def tokens_to_words(token_ids, vocab, special_ids):
    return [vocab.itos[t] for t in token_ids if t not in special_ids]

def refs_for_image(img_name, dataset, vocab, special_ids):
    return [
        tokens_to_words(vocab.numericalize(c), vocab, special_ids)
        for c in dataset.image_to_captions.get(img_name, [])
    ]

def forward_scheduled(model, images, captions, sampling_ratio, amp_dtype):
    if sampling_ratio == 0.0:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            return model(images, captions)
    features = model.encoder(images)
    B, T = captions.shape
    d = model.decoder.d_model
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits_ng = model.decoder(features, captions)
        pred_tokens = logits_ng.argmax(-1)
    input_toks = captions[:, :-1].clone()
    for t in range(1, T - 1):
        mask = torch.rand(B, device=captions.device) < sampling_ratio
        input_toks[mask, t] = pred_tokens[mask, t - 1].detach()
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        T2 = input_toks.size(1)
        x = model.decoder.pos_enc(
            model.decoder.embed(input_toks) * math.sqrt(d)
        )
        out = model.decoder.transformer(
            tgt=x, memory=features,
            tgt_mask=model.decoder._causal_mask(T2, x.device),
            tgt_key_padding_mask=(input_toks == 0),
        )
        return model.decoder.output_proj(out)


# ───────────────────────────────────────────────────────────────
#  BATCHED BEAM SEARCH
#  Expands the batch B to B*beam_size, runs all beams in parallel.
#  16–32x faster than calling B=1 beam_search in a Python loop.
# ───────────────────────────────────────────────────────────────
@torch.no_grad()
def beam_search_batch(decoder, features, start_idx, end_idx,
                      max_len=40, beam_size=5, length_penalty=0.7):
    """
    features: (B, S, D)
    Returns: list of B token-lists (start/end already stripped)
    """
    B, S, D = features.shape
    device  = features.device

    # Expand memory: (B, S, D) -> (B*beam, S, D)
    mem = (features.unsqueeze(1)
                   .expand(B, beam_size, S, D)
                   .reshape(B * beam_size, S, D))

    # tokens: (B*beam, 1)
    tokens = torch.full((B * beam_size, 1), start_idx,
                        dtype=torch.long, device=device)

    # scores: (B, beam) — log-probs. Only beam-0 is live at start.
    scores = torch.full((B, beam_size), float("-inf"), device=device)
    scores[:, 0] = 0.0

    finished = torch.zeros(B * beam_size, dtype=torch.bool, device=device)

    for _ in range(max_len):
        T   = tokens.size(1)
        x   = decoder.pos_enc(decoder.embed(tokens) * math.sqrt(D))
        out = decoder.transformer(
            tgt=x, memory=mem,
            tgt_mask=decoder._causal_mask(T, device),
        )
        logp = torch.log_softmax(decoder.output_proj(out[:, -1]), dim=-1)
        V    = logp.size(-1)

        # Force finished beams to emit <end>
        logp[finished] = float("-inf")
        logp[finished, end_idx] = 0.0

        # (B, beam, V) — add cumulative scores
        logp   = logp.reshape(B, beam_size, V)
        total  = scores.unsqueeze(-1) + logp        # (B, beam, V)

        # Pick top-beam candidates per image
        total_flat          = total.reshape(B, beam_size * V)
        top_scores, top_idx = total_flat.topk(beam_size, dim=-1)
        beam_ids            = top_idx // V
        token_ids           = top_idx %  V

        # Reorder token history to match new beam assignment
        T_cur     = tokens.size(1)
        toks3     = tokens.reshape(B, beam_size, T_cur)
        bid_exp   = beam_ids.unsqueeze(-1).expand(B, beam_size, T_cur)
        toks3     = toks3.gather(1, bid_exp)
        toks3     = torch.cat([toks3, token_ids.unsqueeze(-1)], dim=-1)
        tokens    = toks3.reshape(B * beam_size, -1)
        scores    = top_scores

        finished  = (tokens[:, -1] == end_idx)
        if finished.reshape(B, beam_size).all(-1).all():
            break

    # Length-normalised best beam per image
    T_final     = tokens.size(1)
    lengths     = (tokens != end_idx).float().sum(-1).clamp(min=1)
    norm_sc     = (scores.reshape(-1) /
                   lengths ** length_penalty).reshape(B, beam_size)
    best_beam   = norm_sc.argmax(-1)                # (B,)

    toks3       = tokens.reshape(B, beam_size, T_final)
    results     = []
    for i in range(B):
        seq = toks3[i, best_beam[i]].tolist()
        out_seq = []
        for t in seq:
            if t == start_idx:
                continue
            if t == end_idx:
                break
            out_seq.append(t)
        results.append(out_seq)
    return results


# ───────────────────────────────────────────────────────────────
#  MAIN
# ───────────────────────────────────────────────────────────────
def main():
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Device: {device}  |  AMP dtype: {amp_dtype}")

    # Hyperparameters
    D_MODEL, NHEAD, NUM_LAYERS, DIM_FF, DROPOUT = 512, 8, 4, 2048, 0.1
    BATCH_SIZE, GRAD_ACCUM = 64, 2
    EPOCHS, WARMUP_EPS, PATIENCE = 60, 5, 10
    FREQ_THRESH, LABEL_SMOOTH, MAX_GRAD_NORM = 3, 0.05, 3.0
    DEC_LR, ENC_LR_P2, ENC_LR_P3 = 3e-4, 1e-5, 5e-6
    PHASE2_EPOCH, PHASE3_EPOCH = 4, 20
    SS_START, SS_END, SS_MAX = 10, 40, 0.25
    BEAM_SIZE, MAX_GEN_LEN = 5, 40

    # How often to run the slow (but more accurate) beam-search BLEU eval.
    # Every other epoch uses fast batched greedy instead.
    # Set to 1 for beam every epoch (slow), 999 to never use beam.
    BEAM_EVAL_EVERY = 5

    # Dataset
    dataset = FlickrDataset(
        root_dir="dataset/resized_images",
        captions_file="dataset/captions.txt",
        freq_threshold=FREQ_THRESH,
    )
    VOCAB     = dataset.vocab
    PAD_IDX   = VOCAB.stoi["<pad>"]
    START_IDX = VOCAB.stoi["<start>"]
    END_IDX   = VOCAB.stoi["<end>"]
    SPECIAL   = {VOCAB.stoi.get(t)
                 for t in ["<pad>","<start>","<end>","<unk>"]
                 if t in VOCAB.stoi}

    train_size = int(0.9 * len(dataset))
    val_size   = len(dataset) - train_size
    train_sub, val_sub = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    val_wrapped = ValSubset(val_sub, build_val_transform())

    nw = 8
    lkw = dict(collate_fn=collate_fn, num_workers=nw,
               pin_memory=(device=="cuda"), prefetch_factor=2,
               persistent_workers=True)
    train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, **lkw)
    val_loader   = DataLoader(val_wrapped, batch_size=BATCH_SIZE, shuffle=False, **lkw)
    print(f"Train: {len(train_loader):,} batches | Val: {len(val_loader):,} batches")

    # Model
    model = CaptionModel(
        vocab_size=len(VOCAB), d_model=D_MODEL, nhead=NHEAD,
        num_layers=NUM_LAYERS, dim_feedforward=DIM_FF, dropout=DROPOUT,
    ).to(device)

    if hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("torch.compile() enabled")
        except Exception as e:
            print(f"torch.compile() skipped: {e}")

    raw = getattr(model, "_orig_mod", model)
    total, trainable = raw.count_params()
    print(f"Params: {total:,} total | {trainable:,} trainable at init")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=LABEL_SMOOTH)

    dec_p  = list(raw.decoder.named_parameters())
    proj_p = list(raw.encoder.proj.named_parameters())
    dec_decay, dec_nodecay = get_no_decay_params(dec_p + proj_p)

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_decay,   "lr": DEC_LR,  "weight_decay": 1e-4},
            {"params": dec_nodecay, "lr": DEC_LR,  "weight_decay": 0.0},
            {"params": list(raw.encoder.backbone.parameters()),
             "lr": 0.0, "weight_decay": 1e-5},
        ],
        betas=(0.9, 0.98), eps=1e-9,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(WARMUP_EPS, EPOCHS)
    )
    scaler = GradScaler() if amp_dtype == torch.float16 else None

    best_bleu, patience_c, cur_phase = 0.0, 0, 1
    smooth = SmoothingFunction().method1

    for epoch in range(EPOCHS):

        # Phase transitions
        enc = raw.encoder
        if epoch == PHASE2_EPOCH and cur_phase < 2:
            cur_phase = 2; enc.set_phase(2)
            optimizer.param_groups[2]["lr"] = ENC_LR_P2
            print(f"\n🔓 Phase 2 (lr={ENC_LR_P2:.0e})")
        if epoch == PHASE3_EPOCH and cur_phase < 3:
            cur_phase = 3; enc.set_phase(3)
            optimizer.param_groups[2]["lr"] = ENC_LR_P3
            print(f"\n🔓 Phase 3 (lr={ENC_LR_P3:.0e})")

        ss = get_sampling_ratio(epoch, SS_START, SS_END, SS_MAX)

        # ── TRAIN ──────────────────────────────────────────────
        model.train()
        tr_loss = correct = total_toks = 0
        optimizer.zero_grad()

        for step, (imgs, caps, _) in enumerate(
            tqdm(train_loader, desc=f"Ep {epoch+1:02d}/{EPOCHS} [Train]")
        ):
            imgs = imgs.to(device, non_blocking=True)
            caps = caps.to(device, non_blocking=True)
            logits  = forward_scheduled(model, imgs, caps, ss, amp_dtype)
            targets = caps[:, 1:]
            loss    = criterion(logits.reshape(-1, logits.shape[-1]),
                                targets.reshape(-1)) / GRAD_ACCUM
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_loader):
                if scaler:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scaler.step(optimizer); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    optimizer.step()
                optimizer.zero_grad()
            tr_loss    += loss.item() * GRAD_ACCUM
            preds       = logits.argmax(-1)
            mask        = targets != PAD_IDX
            correct    += ((preds == targets) * mask).sum().item()
            total_toks += mask.sum().item()

        scheduler.step()
        tr_loss  /= len(train_loader)
        tr_acc    = correct / total_toks if total_toks else 0.0

        # ── VALIDATE ───────────────────────────────────────────
        model.eval()
        val_loss = val_correct = val_total = 0
        use_beam = ((epoch + 1) % BEAM_EVAL_EVERY == 0 or epoch == EPOCHS - 1)
        mode_tag = "beam" if use_beam else "greedy~"

        all_hyps, all_refs, meteor_list = [], [], []
        dec_mod = raw.decoder
        enc_mod = raw.encoder

        with torch.no_grad():
            for imgs, caps, img_names in tqdm(
                val_loader,
                desc=f"Ep {epoch+1:02d}/{EPOCHS} [Val/{mode_tag}]",
                leave=False,
            ):
                imgs = imgs.to(device, non_blocking=True)
                caps = caps.to(device, non_blocking=True)

                # CE loss
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits  = raw(imgs, caps)
                targets = caps[:, 1:]
                loss    = criterion(logits.reshape(-1, logits.shape[-1]),
                                    targets.reshape(-1))
                val_loss    += loss.item()
                preds        = logits.argmax(-1)
                mask         = targets != PAD_IDX
                val_correct += ((preds == targets) * mask).sum().item()
                val_total   += mask.sum().item()

                # Caption generation — BATCHED (key fix)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    features = enc_mod(imgs)

                if use_beam:
                    # Batched beam search — full GPU utilisation
                    gen_batch = beam_search_batch(
                        dec_mod, features, START_IDX, END_IDX,
                        max_len=MAX_GEN_LEN, beam_size=BEAM_SIZE,
                    )
                else:
                    # Batched greedy — single pass for entire batch
                    gen_tensor = dec_mod.generate(
                        features, START_IDX, END_IDX, max_len=MAX_GEN_LEN
                    )
                    gen_batch = [
                        [t for t in row.tolist() if t not in SPECIAL]
                        for row in gen_tensor
                    ]

                for i, gen_tokens in enumerate(gen_batch):
                    hyp = tokens_to_words(gen_tokens, VOCAB, SPECIAL)
                    ref = refs_for_image(img_names[i], dataset, VOCAB, SPECIAL)
                    if not hyp or not ref or len(set(hyp)) <= 1:
                        continue
                    all_hyps.append(hyp)
                    all_refs.append(ref)
                    meteor_list.append(meteor_score(ref, hyp))

        val_loss /= len(val_loader)
        val_acc   = val_correct / val_total if val_total else 0.0
        bleu4     = corpus_bleu(all_refs, all_hyps,
                                smoothing_function=smooth) if all_hyps else 0.0
        meteor    = (sum(meteor_list)/len(meteor_list)) if meteor_list else 0.0

        print(
            f"\n── Ep {epoch+1:02d}/{EPOCHS} ───────────────────────────────────────\n"
            f"  Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc:.4f}\n"
            f"  Val   Loss: {val_loss:.4f}  Val   Acc: {val_acc:.4f}\n"
            f"  BLEU-4({mode_tag}): {bleu4:.4f}   METEOR: {meteor:.4f}\n"
            f"  ss={ss:.2f}  phase={cur_phase}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # ── LOG FILE SETUP ─────────────────────────────
        log_file = "generated_report.txt"

        # ── WRITE TO FILE ─────────────────────────────
        with open(log_file, "a") as f:
            f.write(
                f"{epoch+1},"
                f"{tr_loss:.4f},{tr_acc:.4f},"
                f"{val_loss:.4f},{val_acc:.4f},"
                f"{bleu4:.4f},{meteor:.4f}\n"
            )

        if bleu4 > best_bleu:
            best_bleu = bleu4; patience_c = 0
            torch.save({"epoch": epoch+1, "state_dict": raw.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "val_acc": val_acc, "bleu4": bleu4,
                        "meteor": meteor, "vocab": VOCAB}, "models/best_model.pth")
            print(f"  ✅ Saved best model  (BLEU-4 = {bleu4:.4f})")
        else:
            patience_c += 1
            print(f"  ⚠️  No improvement ({patience_c}/{PATIENCE})")
            if patience_c >= PATIENCE:
                print("  🛑 Early stopping!")
                break

    print(f"\n✅ Done. Best BLEU-4: {best_bleu:.4f}")

    




if __name__ == "__main__":
    main()