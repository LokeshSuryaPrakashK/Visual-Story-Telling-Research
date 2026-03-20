import os
import traceback
import torch
from flask import Flask, render_template, request
from PIL import Image
import torchvision.transforms as transforms

from model import CaptionModel
from utils import FlickrDataset

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset (for vocab)
dataset = FlickrDataset("../dataset/resized_images", "../dataset/captions.txt")

start_idx = dataset.vocab.stoi["<start>"]
end_idx   = dataset.vocab.stoi["<end>"]
special   = {dataset.vocab.stoi.get(t, i)
             for i, t in enumerate(["<pad>", "<start>", "<end>", "<unk>"])}

# Load model
model = CaptionModel(embed_size=256, hidden_size=512,
                     vocab_size=len(dataset.vocab)).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
print(f"Model loaded on {device}. Vocab size: {len(dataset.vocab)}")

# Inference transform (no random crop/flip)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


def generate_caption(image_path, max_len=25, use_beam=False):
    try:
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features = model.encoder(image)           # (1, 49, 512)

            if use_beam:
                # Beam search for better quality
                gen = model.decoder.beam_search(
                    features, start_idx, end_idx, max_len=max_len, beam_size=3
                )                                         # list of token indices
            else:
                # Greedy decoding
                gen = model.decoder.generate(
                    features, start_idx, end_idx, max_len=max_len
                )                                         # (1, steps)

        if use_beam:
            words = [dataset.vocab.itos[i] for i in gen
                     if i not in special]
        else:
            words = [dataset.vocab.itos[i.item()] for i in gen[0]
                     if i.item() not in special]

        print(f"Generated: {words}")
        return " ".join(words) if words else "Could not generate a caption."

    except Exception:
        traceback.print_exc()
        return "Error generating caption."


@app.route("/", methods=["GET", "POST"])
def index():
    caption    = None
    image_path = None
    use_beam   = False

    if request.method == "POST":
        file = request.files.get("image")
        use_beam = request.form.get("beam_search") == "on"

        if file and file.filename:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            caption    = generate_caption(path, use_beam=use_beam)
            image_path = path

    return render_template("index.html", caption=caption, image=image_path, use_beam=use_beam)


if __name__ == "__main__":
    app.run(debug=True)
