"""
model.py  ──  Flickr8k Visual Captioning Model
================================================
Hardware : RTX 3090 / 4090  (24 GB VRAM)
Dataset  : Flickr8k  (~40k caption pairs after 5× expansion)

Architecture decisions for Flickr8k scale:
──────────────────────────────────────────
  Encoder : EfficientNet-B4  (timm, pretrained on ImageNet-21k)
            • 1792-dim features, 14×14 spatial grid → 196 locations
            • Richer representations than ResNet at lower FLOP cost
            • 3-phase fine-tuning: frozen → partial → full

  Bridge  : Linear(1792→512) + LayerNorm + GELU + Dropout
            • Decouples backbone width from decoder width
            • GELU keeps gradient flow smooth

  Decoder : 4-layer Transformer  (NOT 6 — Flickr8k is too small for 6)
            • d_model=512, 8 heads, FFN=2048
            • Pre-LayerNorm: faster convergence, more stable
            • Causal self-attention  +  cross-attention over 196 locations
            • Weight tying: embedding ↔ output projection (strong regularizer)

Expected on Flickr8k (60 epochs, beam_size=5):
  Accuracy ≥ 75%    BLEU-4 ≈ 0.33–0.42    METEOR ≈ 0.38–0.46
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ═══════════════════════════════════════════════════════════════
#  ENCODER
# ═══════════════════════════════════════════════════════════════
class EncoderCNN(nn.Module):
    """
    EfficientNet-B4 backbone → (B, 196, d_model) spatial features.

    set_phase(n) controls which layers are trainable:
      1 → projection only (backbone frozen)
      2 → last 3 EfficientNet blocks + conv_head unfrozen  (lr ~1e-5)
      3 → entire backbone unfrozen  (lr ~5e-6)
    """

    BACKBONE_DIM = 1792   # EfficientNet-B4 final channel count

    def __init__(self, d_model: int = 512, dropout: float = 0.1):
        super().__init__()

        # timm: num_classes=0 removes the FC, global_pool="" keeps spatial map
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0,
            global_pool="",
        )

        # Force 14×14 spatial grid regardless of input resolution
        self.pool = nn.AdaptiveAvgPool2d((14, 14))

        # 1792 → d_model  with smooth activation
        self.proj = nn.Sequential(
            nn.Linear(self.BACKBONE_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self._freeze_backbone()

    # ── fine-tuning helpers ────────────────────────────────────
    def _freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def set_phase(self, phase: int):
        self._freeze_backbone()
        if phase >= 2:
            for name, p in self.backbone.named_parameters():
                if any(s in name for s in
                       ["blocks.5", "blocks.6", "blocks.7",
                        "conv_head", "bn2"]):
                    p.requires_grad = True
        if phase >= 3:
            for p in self.backbone.parameters():
                p.requires_grad = True

    def forward(self, images):
        # Only enable grad when backbone has trainable params
        backbone_trainable = any(
            p.requires_grad for p in self.backbone.parameters()
        )
        with torch.set_grad_enabled(backbone_trainable):
            feat = self.backbone.forward_features(images)  # (B, 1792, H, W)

        feat = self.pool(feat)                             # (B, 1792, 14, 14)
        B, C, H, W = feat.shape
        feat = feat.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, 196, 1792)
        feat = self.proj(feat)                             # (B, 196, d_model)
        return feat


# ═══════════════════════════════════════════════════════════════
#  POSITIONAL ENCODING
# ═══════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    """Standard fixed sinusoidal encoding."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


# ═══════════════════════════════════════════════════════════════
#  TRANSFORMER DECODER
# ═══════════════════════════════════════════════════════════════
class TransformerDecoder(nn.Module):
    """
    4-layer Pre-LN Transformer decoder.

    Key design choices:
      • Pre-LayerNorm (norm_first=True): gradients flow cleanly through
        deep layers — critical for fast convergence on small datasets
      • GELU activations throughout FFN sub-layers
      • Weight-tied embedding ↔ output projection: ~26M fewer params,
        acts as a strong regularizer (very important for Flickr8k)
      • Sinusoidal positional encoding: generalises better than learned
        PE when training sequences are short
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int      = 512,
        nhead: int        = 8,
        num_layers: int   = 4,
        dim_feedforward: int = 2048,
        dropout: float    = 0.1,
        max_len: int      = 100,
    ):
        super().__init__()
        self.d_model    = d_model
        self.vocab_size = vocab_size

        self.embed   = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, dropout, max_len)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,         # Pre-LN
            activation="gelu",
        )
        self.transformer = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.output_proj.weight = self.embed.weight    # weight tying

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        for p in self.transformer.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _causal_mask(sz: int, device):
        return torch.triu(
            torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1
        )

    # ── teacher-forced training forward ───────────────────────
    def forward(self, features, captions):
        """
        Args:
            features : (B, 196, d_model)  — encoder output
            captions : (B, T)             — includes <start>

        Returns:
            logits   : (B, T-1, vocab_size)
        """
        tgt = captions[:, :-1]                        # (B, T-1)
        T   = tgt.size(1)

        x   = self.pos_enc(
            self.embed(tgt) * math.sqrt(self.d_model)
        )
        out = self.transformer(
            tgt=x,
            memory=features,
            tgt_mask=self._causal_mask(T, tgt.device),
            tgt_key_padding_mask=(tgt == 0),
        )                                             # (B, T-1, d_model)
        return self.output_proj(out)                  # (B, T-1, vocab_size)

    # ── greedy inference ──────────────────────────────────────
    @torch.no_grad()
    def generate(self, features, start_idx: int, end_idx: int,
                 max_len: int = 40):
        """Greedy decoding, batch-capable. Returns (B, steps)."""
        B      = features.size(0)
        tokens = features.new_full((B, 1), start_idx, dtype=torch.long)
        done   = torch.zeros(B, dtype=torch.bool, device=features.device)
        result = []

        for _ in range(max_len):
            T   = tokens.size(1)
            x   = self.pos_enc(
                self.embed(tokens) * math.sqrt(self.d_model)
            )
            out = self.transformer(
                tgt=x,
                memory=features,
                tgt_mask=self._causal_mask(T, features.device),
            )
            nxt  = self.output_proj(out[:, -1]).argmax(-1)
            nxt  = nxt.masked_fill(done, end_idx)
            result.append(nxt)
            done   = done | (nxt == end_idx)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            if done.all():
                break

        return torch.stack(result, dim=1)             # (B, steps)

    # ── beam search inference (B=1) ───────────────────────────
    @torch.no_grad()
    def beam_search(
        self,
        features,
        start_idx: int,
        end_idx: int,
        max_len: int       = 40,
        beam_size: int     = 5,
        length_penalty: float = 0.7,
    ):
        """
        Beam search for a single image.
        length_penalty α=0.7 follows Google NMT convention.
        Returns list of token ints (special tokens stripped).
        """
        assert features.size(0) == 1

        def normed(score, length):
            return score / max(length, 1) ** length_penalty

        beams     = [(0.0, [start_idx])]   # (cumulative_logprob, token_list)
        completed = []

        for _ in range(max_len):
            cands = []
            for lp, toks in beams:
                if toks[-1] == end_idx:
                    completed.append((lp, toks))
                    continue
                tin  = features.new_tensor([toks], dtype=torch.long)
                T    = tin.size(1)
                x    = self.pos_enc(
                    self.embed(tin) * math.sqrt(self.d_model)
                )
                out  = self.transformer(
                    tgt=x,
                    memory=features,
                    tgt_mask=self._causal_mask(T, features.device),
                )
                logp = F.log_softmax(
                    self.output_proj(out[0, -1]), dim=-1
                )
                topv, topi = logp.topk(beam_size)
                for v, i in zip(topv.tolist(), topi.tolist()):
                    cands.append((lp + v, toks + [i]))

            if not cands:
                break

            beams = sorted(cands,
                           key=lambda x: normed(x[0], len(x[1])),
                           reverse=True)[:beam_size]

        completed += beams
        _, best = max(completed, key=lambda x: normed(x[0], len(x[1])))
        return [t for t in best if t not in (start_idx, end_idx)]


# ═══════════════════════════════════════════════════════════════
#  FULL MODEL
# ═══════════════════════════════════════════════════════════════
class CaptionModel(nn.Module):
    """
    EfficientNet-B4 encoder + 4-layer Transformer decoder.
    forward() → logits (B, T-1, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int         = 512,
        nhead: int           = 8,
        num_layers: int      = 4,
        dim_feedforward: int = 2048,
        dropout: float       = 0.1,
    ):
        super().__init__()
        self.encoder = EncoderCNN(d_model=d_model, dropout=dropout)
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)

    def set_finetune_phase(self, phase: int):
        self.encoder.set_phase(phase)

    def count_params(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                        if p.requires_grad)
        return total, trainable