
from PIL import Image
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Original lighthouse photo
input_path = BASE_DIR / "input" / "input.jpg"

# CUDA input image
output_path = BASE_DIR / "input" / "test_image.pgm"

if not input_path.exists():
    print("ERROR: Original photo not found!")
    print("Please check that input/input.jpg exists.")
    raise SystemExit(1)

# Open photo, convert to grayscale and resize
image = Image.open(input_path).convert("L")
image = image.resize((1024, 1024))

# Save as PGM for CUDA program
image.save(output_path)

print("REAL PHOTO PREPARED SUCCESSFULLY!")
print(f"Saved grayscale image: {output_path}")
print("Image size: 1024 x 1024")
