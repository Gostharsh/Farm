import os
import cv2
from tqdm import tqdm

# Paths
images_dir = "images1"
masks_dir = "masks1"
out_images_dir = "subtiles/images"
out_masks_dir = "subtiles/masks"

# Create output directories if they don't exist
os.makedirs(out_images_dir, exist_ok=True)
os.makedirs(out_masks_dir, exist_ok=True)

# Tiling size
tile_size = 512

# Function to tile both image and mask
def tile_image_and_mask(image, mask, base_name):
    h, w = image.shape[:2]
    count = 0
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            img_tile = image[y:y+tile_size, x:x+tile_size]
            mask_tile = mask[y:y+tile_size, x:x+tile_size]

            if img_tile.shape[0] == tile_size and img_tile.shape[1] == tile_size:
                img_out_path = os.path.join(out_images_dir, f"{base_name}_{count:03d}.png")
                mask_out_path = os.path.join(out_masks_dir, f"{base_name}_{count:03d}_mask.png")
                cv2.imwrite(img_out_path, img_tile)
                cv2.imwrite(mask_out_path, mask_tile)
                count += 1

# Main processing
image_files = sorted(os.listdir(images_dir))

for image_file in tqdm(image_files):
    if not image_file.endswith(".png"):
        continue
    
    base_name = image_file.replace(".png", "")
    image_path = os.path.join(images_dir, image_file)
    
    # Match the corresponding mask with _mask.png suffix
    mask_filename = base_name + "_mask.png"
    mask_path = os.path.join(masks_dir, mask_filename)

    # Read image and mask
    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print(f"Could not read image: {image_path}")
        continue
    if mask is None:
        print(f"Could not read mask: {mask_path}")
        continue

    tile_image_and_mask(image, mask, base_name)
