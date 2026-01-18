


import os
import json
import base64
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from labelme import utils

# Fix path with raw string (r"...")
json_dir = r"F:\Farm\jsons"
output_img_dir = r"F:\Farm\images1"
output_mask_dir = r"F:\Farm\masks1"

os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_mask_dir, exist_ok=True)

def json_to_image_and_mask(json_path, image_output_path, mask_output_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    # Decode image
    img_data = data.get("imageData")
    if img_data is None:
        with open(os.path.join(os.path.dirname(json_path), data["imagePath"]), "rb") as img_f:
            img_bytes = img_f.read()
        img_data = base64.b64encode(img_bytes).decode("utf-8")

    image = utils.img_b64_to_arr(img_data)
    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    # Fill polygons
    for shape in data["shapes"]:
        points = np.array(shape["points"], dtype=np.int32)
        cv2.fillPoly(mask, [points], color=255)  # Fill with white (foreground)

    # Save outputs
    Image.fromarray(image).save(image_output_path)
    Image.fromarray(mask).save(mask_output_path)

def main():
    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]
    for json_file in tqdm(json_files):
        json_path = os.path.join(json_dir, json_file)
        base = os.path.splitext(json_file)[0]
        image_output_path = os.path.join(output_img_dir, base + ".png")
        mask_output_path = os.path.join(output_mask_dir, base + "_mask.png")
        json_to_image_and_mask(json_path, image_output_path, mask_output_path)

if __name__ == "__main__":
    main()
