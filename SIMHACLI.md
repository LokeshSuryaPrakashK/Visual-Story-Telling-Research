# SimhaCLI Project Instructions

## Project Overview

**Visual Story Telling** - Image Caption Generation System using Attention-based LSTM

This project implements an image captioning system that generates natural language descriptions for images. It uses a deep learning architecture combining:
- **Encoder**: ResNet-50 CNN pretrained on ImageNet (layers 3-4 fine-tuned)
- **Decoder**: LSTM with Bahdanau-style soft attention mechanism
- **Training**: Teacher forcing with coverage loss, label smoothing, gradient clipping
- **Evaluation**: BLEU-4 and METEOR metrics

The repository contains multiple implementations and a Flask web interface for demo purposes.

## Languages, Frameworks, and Key Dependencies

**Primary Language**: Python 3.8+

**Core ML/Data Stack**:
- PyTorch 2.0+ (deep learning)
- TorchVision 0.15+ (image transforms, pretrained models)
- NLTK 3.8+ (BLEU, METEOR evaluation)
- NumPy 1.24+, Pandas 1.5+ (data handling)
- scikit-learn 1.3+ (metrics, utilities)
- Pillow 9.5+ (image processing)
- timm 0.9+ (PyTorch image models)

**Web Interface**:
- Flask 2.3+ (web server)
- Jinja2 (templates)

**Utilities**:
- tqdm 4.66+ (progress bars)
- matplotlib 3.7+ (visualization)
- ftfy 6.1.1, regex 2023.10.3 (text cleaning)
- transformers, tokenizers (optional NLP utilities)
- CLIP (OpenAI's CLIP model - installed from GitHub)

**Configuration**: `requirements.txt` (pip)

---

## Build, Test, Lint, and Run Commands

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Download NLTK data (required for BLEU/METEOR)
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-pt')"
```

### Data Preprocessing
```bash
# Resize images to 224x224 (expected by model)
python resize.py
```
- Input: `dataset/images/` (original images)
- Output: `dataset/resized_images/` (resized images)

### Training
```bash
# Train the attention LSTM model
cd attention_lstm
python train.py
```
**What happens**:
- Loads dataset from `../dataset/resized_images` and `../dataset/captions.txt`
- Splits 90/10 train/validation
- Uses AdamW optimizer with differential LR (encoder 1e-4, decoder 4e-4)
- Cosine LR scheduler (T_max=30)
- Trains for max 30 epochs with early stopping (patience=5)
- Saves best model to `best_model.pth` (based on validation CE loss)
- Computes BLEU-4 and METEOR each epoch

**Training hyperparameters**:
- Batch size: 16
- Embedding size: 256
- Hidden size: 512
- Attention dim: 256
- Encoder dim: 2048 (ResNet-50 features)
- Dropout: 0.5
- Coverage loss weight: 0.5
- Label smoothing: 0.1
- Gradient clip norm: 5.0

### Web Inference
```bash
# Start Flask app (serves at http://localhost:5000)
cd attention_lstm
python app.py
```
- Upload an image via web interface
- Generates caption using trained `best_model.pth`
- Displays image and caption in templates

**Expected directories** (created automatically):
- `static/uploads/` - uploaded images
- `templates/index.html` - web interface

---

## Architecture

### Project Layout
```
visual_story_telling/
├── dataset/
│   ├── images/              # Original images (unprocessed)
│   ├── resized_images/      # Resized to 224x224 for training
│   └── captions.txt         # Flickr-style captions CSV (image_filename,caption)
├── resize.py                # Preprocessing script
├── requirements.txt         # Python dependencies
├── .gitignore
├── .simhacli/
│   └── config.toml          # SimhaCLI project settings
│
├── attention_lstm/           # Main implementation (use this)
│   ├── model.py             # EncoderCNN, DecoderRNN, Attention, CaptionModel
│   ├── utils.py             # Vocabulary, FlickrDataset, collate_fn
│   ├── train.py             # Training loop with evaluation
│   ├── app.py               # Flask web app for demo
│   ├── best_model.pth       # Trained model weights (created after training)
│   ├── templates/
│   │   └── index.html       # Web interface template
│   └── __pycache__/
│
├── blip_caption/             # Alternative BLIP-based implementation
│   ├── app.py
│   ├── static/
│   ├── templates/index.html
│   └── final_report.txt
│
└── old_codes_lstm/           # Legacy code (avoid)
    ├── app.py
    ├── static/
    └── templates/index.html
```

### Core Modules (`attention_lstm/`)

#### `model.py`
- **EncoderCNN**: ResNet-50 backbone
  - Loads pretrained weights (`ResNet50_Weights.DEFAULT`)
  - Freezes `layer1` and `layer2`, fine-tunes `layer3` and `layer4`
  - Removes FC/avgpool, outputs spatial features `(B, 49, 2048)`
  - Uses adaptive pool to ensure 7x7 spatial grid

- **Attention** (Bahdanau):
  - `encoder_att`: Linear(2048 → 256)
  - `decoder_att`: Linear(hidden → 256)
  - `full_att`: Linear(256 → 1)
  - Returns context vector `(B, 2048)` and alpha weights `(B, 49)`

- **DecoderRNN**:
  - Embedding layer (vocab_size → 256, pad_idx=0)
  - LSTMCell(input=256+2048, hidden=512)
  - Initial hidden state from mean-pooled encoder features
  - Methods: `forward()` (training), `generate()` (greedy), `beam_search()` (beam search)

- **CaptionModel**: Wrapper combining encoder and decoder

#### `utils.py`
- **Vocabulary**:
  - Special tokens: `<pad>`, `<start>`, `<end>`, `<unk>`
  - Builds from caption frequencies (threshold=2)
  - `numericalize()` converts text → token indices

- **FlickrDataset**:
  - Loads images and captions from CSV
  - Captions are cleaned (lowercase, remove non-alpha), wrapped with `<start>`/`<end>`
  - Train-time transforms: Resize(256)→RandomCrop(224)→RandomHFlip→Tensor→Normalize(ImageNet)
  - Handles corrupt images by skipping (recursive fallback)

- **collate_fn**: Pads variable-length caption sequences to max length in batch

#### `train.py`
- Device auto-detection (CUDA if available)
- Data split: 90% train, 10% validation
- Loss: CrossEntropyLoss (ignore_index=PAD, label_smoothing=0.1)
- Optimizer: AdamW with parameter groups (different LR for encoder/decoder)
- Scheduler: CosineAnnealingLR (30 epochs, eta_min=1e-6)
- **Coverage loss**: Penalizes attention that doesn't cover all spatial regions
  - Computed from `alphas` returned by decoder
  - Encourages each of the 49 regions to receive ≥1.0 total attention across timesteps
- Metrics: token accuracy (ignoring pads), BLEU-4, METEOR
- Checkpoint: saves `best_model.pth` on best validation loss
- Early stopping: patience=5 epochs

#### `app.py`
- Flask web server
- Loads dataset (for vocabulary) and model weights at startup
- Inference transform: Resize(224)→Tensor→ImageNet Normalize
- `generate_caption()`:
  - Runs encoder once, calls `decoder.generate()`
  - Filters special tokens from output
- Upload folder: `static/uploads/` (auto-created)
- Route `/`: GET shows form, POST processes image and returns caption

### Data Flow
1. **Preprocessing**: `resize.py` → `dataset/resized_images/`
2. **Training**: `train.py` loads dataset, trains model, saves `best_model.pth`
3. **Inference**: `app.py` loads `best_model.pth`, serves web UI
4. **Alternative**: `blip_caption/app.py` uses HuggingFace BLIP (different model)

---

## Code Conventions

### Naming Patterns
- **Files**: snake_case (`train.py`, `collate_fn`)
- **Classes**: PascalCase (`EncoderCNN`, `DecoderRNN`, `FlickrDataset`)
- **Functions/methods**: snake_case (`generate_caption`, `coverage_loss`)
- **Constants**: UPPER_SNAKE (`PAD_IDX`, `COVERAGE_LAMBDA`)
- **Variables**: snake_case, descriptive

### File Organization
- Core logic in `model.py`, `utils.py`, `train.py`
- Web app isolated in `app.py` + `templates/`
- Models saved as `.pth` (PyTorch checkpoints)
- No package installation; scripts run from project root or subdirs

### Import Style
- Absolute imports within same package: `from model import CaptionModel`
- Standard library first, then third-party, then local
- No `from X import *`

### Error Handling
- Training: minimal; crashes on failure (intentional for debugging)
- Dataset: `__getitem__` recursively retries next index on corrupt image
- App: try/except with traceback print, returns error message to user

### Logging/Progress
- `tqdm` for training/validation loops
- `print()` for epoch summaries and status
- No structured logging (plain text to stdout)

### State Management
- Model weights saved via `torch.save({...}, "best_model.pth")`
- Checkpoint includes epoch, state_dict, optimizer, val_loss, bleu
- Vocabulary built from dataset at runtime (not saved separately)

---

## Key Files with Descriptions

| File | Purpose |
|------|---------|
| `resize.py` | Batch resize all images to 224x224 for dataset preparation |
| `requirements.txt` | Python package dependencies (pip) |
| `attention_lstm/model.py` | Neural network architecture (Encoder, Attention, Decoder, CaptionModel) |
| `attention_lstm/utils.py` | Dataset, vocabulary, data loading utilities |
| `attention_lstm/train.py` | Full training pipeline with evaluation and checkpointing |
| `attention_lstm/app.py` | Flask web application for demo inference |
| `attention_lstm/best_model.pth` | Trained model weights (generated after running train.py) |
| `dataset/captions.txt` | CSV-format image-caption pairs (filename,caption) |
| `attention_lstm/templates/index.html` | Web UI template (Jinja2) |
| `.simhacli/config.toml` | SimhaCLI project-specific configuration |

---

## Development Workflow Notes

### Typical Workflow
1. Prepare dataset: place images in `dataset/images/`, captions in `dataset/captions.txt`
2. Preprocess: `python resize.py` → `dataset/resized_images/`
3. Train: `cd attention_lstm && python train.py`
4. Test: Open `http://localhost:5000` after `python app.py`
5. Tune hyperparameters in `train.py` (embed/hidden sizes, LR, epochs, coverage λ, etc.)

### Environment Setup
- Python 3.8+ recommended
- GPU optional but speeds up training significantly
- If no GPU: training will be slow; consider smaller model or fewer epochs
- No conda env specified; use `myenv/` (gitignored) or system Python

### Dataset Format
`dataset/captions.txt` (CSV, no header):
```
image_1.jpg,A dog running in the park
image_2.jpg,Two people sitting on a bench
...
```
- One or more captions per image (Flickr format)
- Captions cleaned automatically: lowercase, remove non-alphabet chars, wrap with special tokens

### Model Checkpoints
- `best_model.pth` overwritten each time validation loss improves
- To save a specific epoch manually, modify `train.py` or copy the file
- Loading: `model.load_state_dict(torch.load("best_model.pth", map_location=device))`

### Beam Search (Optional)
- Implemented in `DecoderRNN.beam_search()` but not used by default in `app.py`
- To use: replace `model.decoder.generate(...)` with `model.decoder.beam_search(...)`
- Configure beam size (e.g., 3-5) for better quality at cost of speed

### Coverage Loss
- Critical for reducing repetition and encouraging diverse attention
- Do not disable; weight 0.5 is well-tuned
- Applied only during training (not inference)

---

## Project-Specific Rules for SimhaCLI

1. **Always use the `attention_lstm/` implementation** as the primary codebase. The `blip_caption/` and `old_codes_lstm/` directories are for reference/experiments only.

2. **Paths are relative to project root or subdirectory**. When running commands:
   - From project root: `python resize.py`
   - From `attention_lstm/`: `python train.py`, `python app.py`
   - Dataset path in `train.py` and `app.py` uses `../dataset/...` (assumes running from `attention_lstm/`)

3. **Model architecture is fixed** (ResNet-50 encoder, 256-512-2048 dims). Only hyperparameters should be tuned (LR, dropout, epochs, batch size).

4. **Preserve training validation split** (90/10) unless dataset size changes drastically.

5. **Never commit `best_model.pth`** (large binary). It's gitignored implicitly (not in `.gitignore` but should be ignored). Do not add to version control.

6. **When modifying code**:
   - Keep section comments (`══════════════════════════════════════─`) intact for readability.
   - Maintain existing structure; refactor only if necessary.
   - Test by running `train.py` for at least a few epochs to ensure no crashes before committing.

7. **For web app changes**:
   - Edit `attention_lstm/templates/index.html` for frontend.
   - Keep Flask routes simple; no need for REST API.
   - Uploads go to `static/uploads/` (auto-created).

8. **Data preprocessing** must happen before training. The `resize.py` script is a simple utility; if you need more robust preprocessing, enhance it but keep command-line compatibility.

9. **Dependencies are pinned in `requirements.txt`**. When adding new packages, update this file and document in this SIMHACLI.md.

10. **Evaluation metrics** (BLEU, METEOR) are computed on validation set each epoch. Do not remove or alter these without good reason.

---

## Troubleshooting

- **CUDA out of memory**: Reduce batch size in `train.py` (default 16) or use gradient accumulation.
- **Slow training**: Ensure DataLoader `num_workers` > 0 (currently 0 for Windows compatibility). Set to available CPU cores.
- **Poor caption quality**: Increase epochs, adjust coverage λ, check dataset quality, ensure images are properly resized.
- **Web app cannot find model**: Ensure `best_model.pth` exists in `attention_lstm/` before starting `app.py`.
- **NLTK errors**: Run `nltk.download('wordnet')` and `nltk.download('omw-pt')` (or `nltk.download('all')`).

---

## Quick Command Reference

```bash
# One-time setup
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-pt')"

# Preprocess images
python resize.py

# Train (from attention_lstm directory)
cd attention_lstm
python train.py

# Run web demo (in another terminal, after training)
python app.py
# Open http://localhost:5000

# Check training progress
tail -f attention_lstm/train.log  # if you redirect output
```

---

**Created by**: Narasimha Naidu Korrapati (SimhaCLI framework)  
**Model**: stepfun/step-3.5-flash:free