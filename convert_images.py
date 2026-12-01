
from pathlib import Path
from PIL import Image

project = Path(r"C:\CUDA_Theme4")

input_file = project / "input" / "input.jpg"
output_folder = project / "output"

# Create a folder to keep presentation-ready PNG images
png_folder = project / "results" / "images"
png_folder.mkdir(parents=True, exist_ok=True)

# Convert the original input image
img = Image.open(input_file).convert("L")
img.save(png_folder / "input_image.png")

# Convert all CPU and GPU output images
for file in output_folder.glob("*.pgm"):
    img = Image.open(file).convert("L")

    png_name = file.stem + ".png"
    img.save(png_folder / png_name)

    print("Saved:", png_folder / png_name)

print("\nALL IMAGES CONVERTED SUCCESSFULLY!")
print("Images saved in:", png_folder)
