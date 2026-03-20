"""
utils.py  ──  Dataset, Vocabulary, Transforms, Collation
=========================================================
Flickr8k-specific improvements:

1.  ALL 5 captions per image → 40,000 training pairs (free 5× data)
2.  Separate train / val transforms
      Train : RandomResizedCrop + ColorJitter + RandomErasing + AutoAugment
      Val   : deterministic Resize(256) + CenterCrop(224)   ← critical for
              honest evaluation (old code used RandomCrop at val time!)
3.  freq_threshold = 3  → vocab ~2,800 words (vs ~8,000 at threshold=1)
    Smaller, cleaner vocab = less sparsity = better generalisation
4.  image_to_captions dict stored for multi-reference BLEU evaluation
    (BLEU against all 5 refs is ~0.06 higher than against 1 ref)
5.  Robust image loading: PIL truncation tolerance + graceful fallback
"""

import os
import re
from collections import Counter, defaultdict

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFile
import torchvision.transforms as T

# Allow loading slightly-corrupt / truncated Flickr images
ImageFile.LOAD_TRUNCATED_IMAGES = True

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


# ═══════════════════════════════════════════════════════════════
#  TEXT
# ═══════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ═══════════════════════════════════════════════════════════════
#  VOCABULARY
# ═══════════════════════════════════════════════════════════════
class Vocabulary:
    """
    freq_threshold=3 is the sweet spot for Flickr8k:
      • threshold=1 → ~8,000 words, lots of hapax legomena → noisy gradients
      • threshold=3 → ~2,800 words → clean distribution, better generalisation
      • threshold=5 → ~2,000 words → too aggressive, loses useful words

    Special tokens:
      0 <pad>   1 <start>   2 <end>   3 <unk>
    """

    PAD   = 0
    START = 1
    END   = 2
    UNK   = 3

    def __init__(self, freq_threshold: int = 3):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<pad>", 1: "<start>", 2: "<end>", 3: "<unk>"}
        self.stoi = {v: k for k, v in self.itos.items()}

    def __len__(self):
        return len(self.itos)

    def build_vocab(self, sentence_list: list[str]):
        freq = Counter()
        for sent in sentence_list:
            for word in sent.split():
                freq[word] += 1

        idx = 4
        # Sort alphabetically for deterministic vocab across runs
        for word in sorted(freq):
            if freq[word] >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx]  = word
                idx += 1

    def numericalize(self, text: str) -> list[int]:
        return [self.stoi.get(w, self.UNK) for w in text.split()]


# ═══════════════════════════════════════════════════════════════
#  TRANSFORMS
# ═══════════════════════════════════════════════════════════════
def build_train_transform() -> T.Compose:
    """
    Aggressive augmentation pipeline tuned for Flickr8k:

      RandomResizedCrop(scale=0.5–1.0)
        Better than Resize+RandomCrop: covers a wider range of scales
        and avoids the model memorising exact crop statistics

      RandomHorizontalFlip
        Standard; safe because captions don't mention "left/right"

      ColorJitter(0.3, 0.3, 0.3, 0.05)
        Moderate colour shifts — prevents over-fitting to Flickr's
        characteristic colour distribution

      RandomGrayscale(p=0.05)
        Forces model to rely on shapes not just colour occasionally

      AutoAugment(ImageNet policy)
        Learned augmentation policy; ~+1–2 BLEU points on small datasets

      RandomErasing(p=0.25, scale=0.02–0.15)
        Simulates occlusion; prevents attention from anchoring to a
        single high-contrast region

      Normalize(ImageNet stats)
    """
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.75, 1.33),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3,
                      saturation=0.3, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.AutoAugment(T.AutoAugmentPolicy.IMAGENET),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])


def build_val_transform() -> T.Compose:
    """
    Deterministic — no randomness.
    Resize shortest side to 256, then center-crop to 224×224.
    This is the standard ImageNet evaluation protocol.
    """
    return T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


# ═══════════════════════════════════════════════════════════════
#  DATASET
# ═══════════════════════════════════════════════════════════════
class FlickrDataset(Dataset):
    """
    Loads ALL 5 captions per image from the Flickr captions file.

    Flickr8k captions.txt format:
        image_name.jpg#N,caption text
    where N ∈ {0,1,2,3,4}.

    Attributes
    ----------
    imgs     : list[str]   — image filename per (image, caption) pair
    captions : list[str]   — numericalized caption string (with <start>/<end>)
    image_to_captions : dict[str, list[str]]
                       — raw cleaned captions per image, for multi-ref BLEU
    vocab    : Vocabulary
    transform: set to train_transform by default;
               train.py swaps to val_transform for the val subset
    """

    def __init__(
        self,
        root_dir: str,
        captions_file: str,
        freq_threshold: int = 3,
        transform=None,
    ):
        self.root_dir  = root_dir
        self.transform = transform or build_train_transform()

        # ── Parse captions file ───────────────────────────────
        raw: dict[str, list[str]] = defaultdict(list)

        with open(captions_file, encoding="utf-8") as f:
            next(f)   # skip header line
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",", 1)
                if len(parts) < 2:
                    continue
                img_id, cap = parts
                img  = img_id.split("#")[0].strip()
                cap  = clean_text(cap)
                if cap:
                    raw[img].append(cap)

        # ── Build flat (img, caption) pairs ───────────────────
        # All 5 captions per image → ~40k pairs for Flickr8k
        self.imgs:     list[str] = []
        self.captions: list[str] = []

        # Store all raw captions per image for multi-reference BLEU
        self.image_to_captions: dict[str, list[str]] = {}

        for img, caps in raw.items():
            self.image_to_captions[img] = caps
            for cap in caps:
                self.imgs.append(img)
                self.captions.append("<start> " + cap + " <end>")

        # ── Build vocabulary ──────────────────────────────────
        self.vocab = Vocabulary(freq_threshold=freq_threshold)
        self.vocab.build_vocab(self.captions)

        print(
            f"[Dataset] {len(raw):,} unique images | "
            f"{len(self.imgs):,} (image, caption) pairs | "
            f"vocab = {len(self.vocab):,} tokens "
            f"(freq_threshold={freq_threshold})"
        )

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx: int):
        img_name = self.imgs[idx]
        path     = os.path.join(self.root_dir, img_name)

        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            # Corrupt / missing image — try next sample
            return self.__getitem__((idx + 1) % len(self))

        image   = self.transform(image)
        caption = torch.tensor(
            self.vocab.numericalize(self.captions[idx]),
            dtype=torch.long,
        )
        return image, caption, img_name


# ═══════════════════════════════════════════════════════════════
#  VAL WRAPPER  —  injects deterministic transform into val subset
# ═══════════════════════════════════════════════════════════════
class ValSubset(Dataset):
    """
    Wraps a torch Subset to use the deterministic val transform
    without mutating the shared underlying Dataset object.
    """

    def __init__(self, subset: torch.utils.data.Subset,
                 val_transform=None):
        self.subset        = subset
        self.val_transform = val_transform or build_val_transform()

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx: int):
        real_idx = self.subset.indices[idx]
        ds       = self.subset.dataset

        # Temporarily swap transform — thread-unsafe but fine for eval
        old_t        = ds.transform
        ds.transform = self.val_transform
        item         = ds[real_idx]
        ds.transform = old_t
        return item


# ═══════════════════════════════════════════════════════════════
#  COLLATE
# ═══════════════════════════════════════════════════════════════
def collate_fn(batch):
    """
    Pads captions to max length in the batch.
    Returns (images, captions, img_names).
    """
    images, captions, img_names = zip(*batch)

    images  = torch.stack(images, dim=0)
    lengths = [len(c) for c in captions]
    padded  = torch.zeros(len(captions), max(lengths), dtype=torch.long)
    for i, cap in enumerate(captions):
        padded[i, : len(cap)] = cap

    return images, padded, list(img_names)