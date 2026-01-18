# import os
# from PIL import Image
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms
# import torch

# class SegmentationDataset(Dataset):
#     def __init__(self, image_dir, mask_dir, transform=None):
#         self.image_dir = image_dir
#         self.mask_dir = mask_dir
#         self.transform = transform

#         self.image_files = sorted([
#             f for f in os.listdir(image_dir) if f.endswith('.png')
#         ])
    
#     def __len__(self):
#         return len(self.image_files)

#     def __getitem__(self, idx):
#         img_path = os.path.join(self.image_dir, self.image_files[idx])
#         mask_path = os.path.join(self.mask_dir, self.image_files[idx].replace('.png', '_mask.png'))

#         image = Image.open(img_path).convert("RGB")
#         mask = Image.open(mask_path).convert("L")  # grayscale

#         if self.transform:
#             image = self.transform(image)
#             mask = transforms.ToTensor()(mask)
#             mask = (mask > 0.5).float()  # binary mask (0 or 1)

#         return image, mask

# # Define transforms
# def get_transforms():
#     return transforms.Compose([
#         transforms.Resize((512, 512)),  # optional if already 512x512
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Imagenet stats
#                              std=[0.229, 0.224, 0.225])
#     ])

# # Create loaders
# def get_loaders(root_dir, batch_size=4, num_workers=2):
#     train_transform = get_transforms()
#     val_transform = get_transforms()

#     train_dataset = SegmentationDataset(
#         image_dir=os.path.join(root_dir, 'train/images'),
#         mask_dir=os.path.join(root_dir, 'train/masks'),
#         transform=train_transform
#     )

#     val_dataset = SegmentationDataset(
#         image_dir=os.path.join(root_dir, 'val/images'),
#         mask_dir=os.path.join(root_dir, 'val/masks'),
#         transform=val_transform
#     )

#     test_dataset = SegmentationDataset(
#         image_dir=os.path.join(root_dir, 'test/images'),
#         mask_dir=os.path.join(root_dir, 'test/masks'),
#         transform=val_transform
#     )

#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
#     test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

#     return train_loader, val_loader, test_loader 


import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class CustomSegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # grayscale mask

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask





# import os
# from PIL import Image
# from torch.utils.data import Dataset
# import torchvision.transforms as transforms
# import torch
# import random

# class CustomSegmentationDataset(Dataset):
#     def __init__(self, image_dir, mask_dir, mode="train", transform_size=512):
#         self.image_dir = image_dir
#         self.mask_dir = mask_dir
#         self.mode = mode
#         self.image_files = sorted(os.listdir(image_dir))
#         self.mask_files = sorted(os.listdir(mask_dir))
#         self.transform_size = transform_size

#         # Set split ratio
#         split_idx = int(0.8 * len(self.image_files))
#         if mode == "train":
#             self.image_files = self.image_files[:split_idx]
#             self.mask_files = self.mask_files[:split_idx]
#         elif mode == "val":
#             self.image_files = self.image_files[split_idx:]
#             self.mask_files = self.mask_files[split_idx:]

#         self.img_transform = transforms.Compose([
#             transforms.Resize((transform_size, transform_size)),
#             transforms.ToTensor(),
#         ])
#         self.mask_transform = transforms.Compose([
#             transforms.Resize((transform_size, transform_size), interpolation=Image.NEAREST),
#         ])

#     def __len__(self):
#         return len(self.image_files)

#     def __getitem__(self, idx):
#         img_path = os.path.join(self.image_dir, self.image_files[idx])
#         mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

#         image = Image.open(img_path).convert("RGB")
#         mask = Image.open(mask_path).convert("L")

#         image = self.img_transform(image)
#         mask = self.mask_transform(mask)

#         # Convert mask to tensor (class labels 0 and 1)
#         mask = torch.from_numpy((torch.tensor(mask).numpy() > 127).astype("int64"))

#         return image, mask
