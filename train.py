


# import os
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torchvision import transforms
# from dataset_loader import CustomSegmentationDataset
# from torchvision.models.segmentation import deeplabv3_resnet50
# import torchvision.transforms.functional as TF

# from dataset_loader import CustomSegmentationDataset
# from model_deeplab import get_deeplab_model
# # Setup
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# batch_size = 2
# num_epochs = 10
# learning_rate = 0.001

# # Paths
# train_image_dir = "dataset/train/images"
# train_mask_dir = "dataset/train/masks"
# val_image_dir = "dataset/val/images"
# val_mask_dir = "dataset/val/masks"

# # Transforms
# transform = transforms.Compose([
#     transforms.Resize((512, 512)),
#     transforms.ToTensor(),
# ])

# # Datasets
# train_dataset = CustomSegmentationDataset(train_image_dir, train_mask_dir, transform)
# val_dataset = CustomSegmentationDataset(val_image_dir, val_mask_dir, transform)

# # DataLoaders
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# # Model
# model = deeplabv3_resnet50(pretrained=False, num_classes=2)  # adjust num_classes if needed
# model.to(device)

# # Loss and optimizer
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# # Training loop
# for epoch in range(num_epochs):
#     model.train()
#     total_loss = 0
#     for images, masks in train_loader:
#         images = images.to(device)
#         masks = masks.to(device).long().squeeze(1)  # ensure masks are [B, H, W]

#         outputs = model(images)["out"]
#         loss = criterion(outputs, masks)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.4f}")

# torch.save(model.state_dict(), "deeplabv3_model.pth")



import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF

from dataset_loader import CustomSegmentationDataset
from model_deeplab import get_deeplab_model  # ✅ Use your own model loader

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 2
num_epochs = 10
learning_rate = 0.001
num_classes = 2  # change based on your segmentation classes

# Paths
train_image_dir = "dataset/train/images"
train_mask_dir = "dataset/train/masks"
val_image_dir = "dataset/val/images"
val_mask_dir = "dataset/val/masks"

# Transforms
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

# Datasets
train_dataset = CustomSegmentationDataset(train_image_dir, train_mask_dir, transform)
val_dataset = CustomSegmentationDataset(val_image_dir, val_mask_dir, transform)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ✅ Load model using your helper
model = get_deeplab_model(num_classes=num_classes)
model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device).long().squeeze(1)  # ensure masks are [B, H, W]

        outputs = model(images)["out"]
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), "deeplabv3_model.pth")
