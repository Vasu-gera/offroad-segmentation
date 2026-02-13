"""
Final Training Script - Based on Proven 15-Epoch Hybrid (Val IoU 0.4545)
- Uses EXACT configuration that worked
- Batch size 4 for speed
- 30 epochs for convergence
- Original image size (476x266) - proven to work
"""

import os
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

# =========================================================
# Configuration - PROVEN TO WORK
# =========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BATCH_SIZE = 4  # Increased for speed (was 2)
LR = 3e-5
EPOCHS = 30

# ORIGINAL IMAGE SIZE (proven to work!)
IMG_W = int(((960 // 2) // 14) * 14)  # 476
IMG_H = int(((540 // 2) // 14) * 14)  # 266

script_dir = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
TRAIN_DIR = os.path.join(script_dir, "Offroad_Segmentation_Training_Dataset", "train")
SYNTHETIC_DIR_500 = os.path.join(script_dir, "synthetic_diverse_500")
SYNTHETIC_DIR_300 = os.path.join(script_dir, "synthetic_ultra_diverse_300")
VAL_DIR = os.path.join(script_dir, "Offroad_Segmentation_Training_Dataset", "val")

MODEL_PATH = os.path.join(script_dir, "segmentation_head_final.pth")

# =========================================================
# Mask Mapping (11 CLASSES)
# =========================================================

value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5,
    600: 6, 700: 7, 800: 8, 7100: 9, 10000: 10
}

NUM_CLASSES = len(value_map)
print(f"Number of classes: {NUM_CLASSES}")

def convert_mask(mask):
    arr = np.array(mask)
    new = np.zeros_like(arr, dtype=np.uint8)
    for k, v in value_map.items():
        new[arr == k] = v
    return Image.fromarray(new)

# =========================================================
# Dataset
# =========================================================

class MaskDataset(Dataset):
    def __init__(self, root, transform, mask_transform):
        self.img_dir = os.path.join(root, "Color_Images")
        self.mask_dir = os.path.join(root, "Segmentation")
        self.ids = os.listdir(self.img_dir)
        self.transform = transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, name))
        mask = convert_mask(mask)

        img = self.transform(img)
        mask = self.mask_transform(mask)

        return img, mask.squeeze(0).long()

# =========================================================
# Model - ConvNeXt Head (PROVEN)
# =========================================================

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_ch, out_ch, W, H):
        super().__init__()
        self.W, self.H = W, H

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 256, 7, padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(256, 256, 7, padding=3, groups=256),
            nn.GELU(),
            nn.Conv2d(256, 256, 1),
            nn.GELU()
        )

        self.cls = nn.Conv2d(256, out_ch, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.view(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.cls(x)

# =========================================================
# Metrics
# =========================================================

def compute_iou(pred, target, num_classes=NUM_CLASSES):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)

    ious = []
    for c in range(1, num_classes):
        inter = ((pred == c) & (target == c)).sum().float()
        union = ((pred == c) | (target == c)).sum().float()
        if union > 0:
            ious.append((inter / union).item())
    return np.mean(ious) if ious else 0.0

# =========================================================
# Main
# =========================================================

def main():
    # Simple transforms (PROVEN TO WORK)
    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.PILToTensor()
    ])

    # Create datasets
    datasets = [MaskDataset(TRAIN_DIR, transform, mask_transform)]
    
    if os.path.exists(SYNTHETIC_DIR_500):
        datasets.append(MaskDataset(SYNTHETIC_DIR_500, transform, mask_transform))
        print(f"Including 501 synthetic samples")
    
    if os.path.exists(SYNTHETIC_DIR_300):
        datasets.append(MaskDataset(SYNTHETIC_DIR_300, transform, mask_transform))
        print(f"Including 300 ultra-diverse samples")

    train_set = ConcatDataset(datasets)
    val_set = MaskDataset(VAL_DIR, transform, mask_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)

    print(f"Train samples: {len(train_set)}")
    print(f"Val samples: {len(val_set)}")

    # Load DINOv2-Base backbone
    print("Loading DINOv2-Base backbone...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    backbone.eval().to(device)

    # Get embedding dimension
    with torch.no_grad():
        x, _ = train_set[0]
        emb = backbone.forward_features(x.unsqueeze(0).to(device))["x_norm_patchtokens"]
        EMBED_DIM = emb.shape[2]
    
    print(f"Embedding dimension: {EMBED_DIM}")

    # Create model
    model = SegmentationHeadConvNeXt(EMBED_DIM, NUM_CLASSES, IMG_W // 14, IMG_H // 14).to(device)
    print(f"Starting training with {NUM_CLASSES} classes, {EPOCHS} epochs")

    # Simple optimizer (PROVEN)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    
    # Cosine Annealing LR Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # Standard CrossEntropyLoss (PROVEN)
    criterion = nn.CrossEntropyLoss()

    best_iou = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            imgs, masks = imgs.to(device), masks.to(device)

            with torch.no_grad():
                feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

            logits = model(feats)
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)

            loss = criterion(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Validation every 5 epochs
        if epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            ious = []

            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
                    logits = model(feats)
                    logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                    ious.append(compute_iou(logits, masks))

            mean_iou = np.mean(ious)
            print(f"Epoch {epoch} | Loss: {np.mean(losses):.4f} | Val IoU: {mean_iou:.4f} | LR: {current_lr:.2e}")

            if mean_iou > best_iou:
                best_iou = mean_iou
                torch.save(model.state_dict(), MODEL_PATH)
                print("[SAVED] Improved model")
        else:
            print(f"Epoch {epoch} | Loss: {np.mean(losses):.4f} | LR: {current_lr:.2e}")

    print("\n" + "="*60)
    print("FINAL TRAINING COMPLETE!")
    print(f"Best Validation IoU: {best_iou:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    print("="*60)

if __name__ == "__main__":
    main()
