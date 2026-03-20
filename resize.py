import os
from PIL import Image
from tqdm import tqdm

INPUT_FOLDER = "dataset/images"
OUTPUT_FOLDER = "dataset/resized_images"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

SIZE = (224, 224)

image_files = [
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"Found {len(image_files)} images...\n")

for img_name in tqdm(image_files, desc="Resizing Images"):

    input_path = os.path.join(INPUT_FOLDER, img_name)
    output_path = os.path.join(OUTPUT_FOLDER, img_name)

    try:
        img = Image.open(input_path).convert("RGB")
        img = img.resize(SIZE)
        img.save(output_path)

    except Exception as e:
        print(f"❌ Error processing {img_name}: {e}")

print("\n✅ All images resized and saved!")