"""
Test Base Model (Old Architecture) on Various Scenarios
Compatible with the original segmentation head architecture
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import os
import argparse
from tqdm import tqdm

# =========================================================
# Mask Mapping (11 CLASSES)
# =========================================================

value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5,
    600: 6, 700: 7, 800: 8, 7100: 9, 10000: 10
}

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

n_classes = len(value_map)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for k, v in value_map.items():
        new_arr[arr == k] = v
    return new_arr

# =========================================================
# Dataset
# =========================================================

class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None):
        self.image_dir = os.path.join(data_dir, "Color_Images")
        self.mask_dir = os.path.join(data_dir, "Segmentation")
        self.ids = sorted(os.listdir(self.image_dir))
        self.transform = transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img = Image.open(os.path.join(self.image_dir, name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, name))
        mask = convert_mask(mask)

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(Image.fromarray(mask))

        return img, mask.squeeze(0).long(), name

# =========================================================
# OLD Model Architecture (Original SegHead)
# =========================================================

class SegHead(nn.Module):
    """Original segmentation head architecture from base model."""
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.W, self.H = tokenW, tokenH
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1),
            nn.GELU(),

            nn.Conv2d(256, 256, 3, padding=2, dilation=2, groups=256),
            nn.GELU(),

            nn.Conv2d(256, 256, 3, padding=4, dilation=4, groups=256),
            nn.GELU(),

            nn.Conv2d(256, out_channels, 1)
        )

    def forward(self, x):
        B, N, C = x.shape
        x = x.view(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.net(x)

# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="MODELS TRAINED/segmentation_head.pth")
    parser.add_argument("--data_dir", type=str, default="Offroad_Segmentation_testImages")
    parser.add_argument("--save_dir", type=str, default="predictions_base_model")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    IMG_W = int(((960 // 2) // 14) * 14)
    IMG_H = int(((540 // 2) // 14) * 14)

    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.PILToTensor()
    ])

    print(f"Loading test data from {args.data_dir}...")
    dataset = MaskDataset(args.data_dir, transform, mask_transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    print(f"Loaded {len(dataset)} test samples")

    print("Loading DINOv2-Small backbone (base model uses Small, not Base)...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg").to(device)
    backbone.eval()

    with torch.no_grad():
        sample, _, _ = dataset[0]
        embed_dim = backbone.forward_features(sample.unsqueeze(0).to(device))["x_norm_patchtokens"].shape[2]
    
    print(f"Embedding dimension: {embed_dim}")

    print(f"Loading BASE model from {args.model_path}...")
    # Base model has 10 classes (not 11)
    base_n_classes = 10
    model = SegHead(embed_dim, base_n_classes, IMG_W // 14, IMG_H // 14).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Base model loaded successfully!")

    # Per-class IoU tracking
    class_ious = [[] for _ in range(n_classes)]

    print("\nRunning evaluation...")
    with torch.no_grad():
        for img, mask, name in tqdm(loader, desc="Testing"):
            img, mask = img.to(device), mask.to(device)

            feats = backbone.forward_features(img)["x_norm_patchtokens"]
            logits = model(feats)
            logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)

            pred = torch.argmax(logits, dim=1)

            # Compute per-class IoU
            for c in range(n_classes):
                inter = ((pred == c) & (mask == c)).sum().float()
                union = ((pred == c) | (mask == c)).sum().float()
                if union > 0:
                    class_ious[c].append((inter / union).item())

    # Calculate mean IoU (excluding background)
    all_ious = []
    for c in range(1, n_classes):
        if class_ious[c]:
            all_ious.extend(class_ious[c])
    
    mean_iou = np.mean(all_ious) if all_ious else 0.0

    # Print results
    print("\n" + "="*50)
    print("BASE MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Mean IoU:          {mean_iou:.4f}")
    print("="*50)
    print()
    print("Per-Class IoU:")
    print("-" * 40)
    
    for c in range(n_classes):
        if class_ious[c]:
            class_mean = np.mean(class_ious[c])
            print(f"  {class_names[c]:20s}: {class_mean:.4f}")
        else:
            print(f"  {class_names[c]:20s}: N/A")

    # Save results
    with open(os.path.join(args.save_dir, "evaluation_metrics.txt"), "w") as f:
        f.write("BASE MODEL EVALUATION RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Mean IoU:          {mean_iou:.4f}\n")
        f.write("="*50 + "\n")
        f.write("\n")
        f.write("Per-Class IoU:\n")
        f.write("-" * 40 + "\n")
        
        for c in range(n_classes):
            if class_ious[c]:
                class_mean = np.mean(class_ious[c])
                f.write(f"  {class_names[c]:20s}: {class_mean:.4f}\n")
            else:
                f.write(f"  {class_names[c]:20s}: N/A\n")
    
    print(f"\nResults saved to {args.save_dir}/evaluation_metrics.txt")

if __name__ == "__main__":
    main()
