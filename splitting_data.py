
import os
import shutil
import random

image_dir = "subtiles/images"
mask_dir = "subtiles/masks"

output_base = "dataset"
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# Create folders
for split in ["train", "val", "test"]:
    os.makedirs(f"{output_base}/{split}/images", exist_ok=True)
    os.makedirs(f"{output_base}/{split}/masks", exist_ok=True)

# All base names (without mask suffix)
all_images = [f for f in os.listdir(image_dir) if f.endswith(".png")]
all_images = sorted(all_images)
random.shuffle(all_images)

total = len(all_images)
train_end = int(train_ratio * total)
val_end = train_end + int(val_ratio * total)

splits = {
    "train": all_images[:train_end],
    "val": all_images[train_end:val_end],
    "test": all_images[val_end:]
}

# Move files
for split, image_files in splits.items():
    for img_file in image_files:
        base = img_file.replace(".png", "")
        mask_file = f"{base}_mask.png"

        shutil.copy(os.path.join(image_dir, img_file), f"{output_base}/{split}/images/{img_file}")
        shutil.copy(os.path.join(mask_dir, mask_file), f"{output_base}/{split}/masks/{mask_file}")
