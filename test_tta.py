"""
Test Script with Test-Time Augmentation (TTA)
Flips images during testing and averages predictions for better accuracy
Expected gain: +1-2% accuracy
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
import matplotlib.pyplot as plt

# =========================================================
# Mask Mapping (11 CLASSES)
# =========================================================

value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5,
    600: 6, 700: 7, 800: 8, 7100: 9, 10000: 10
}

n_classes = len(value_map)

palette = np.array([
    [0, 0, 0], [34, 139, 34], [0, 255, 0], [210, 180, 140],
    [139, 90, 43], [128, 128, 0], [255, 105, 180], [139, 69, 19],
    [128, 128, 128], [160, 82, 45], [135, 206, 235]
], dtype=np.uint8)

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for k, v in value_map.items():
        new_arr[arr == k] = v
    return new_arr

def colorize(mask):
    return palette[mask]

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

        orig = np.array(img)

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(Image.fromarray(mask))

        return img, mask.squeeze(0).long(), name, orig

# =========================================================
# Model
# =========================================================

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, 7, padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(256, 256, 7, padding=3, groups=256),
            nn.GELU(),
            nn.Conv2d(256, 256, 1),
            nn.GELU()
        )

        self.cls = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.view(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block(x)
        return self.cls(x)

# =========================================================
# Metrics
# =========================================================

def compute_iou(pred, target):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    ious = []
    for cls in range(1, n_classes):
        inter = ((pred == cls) & (target == cls)).sum().float()
        union = ((pred == cls) | (target == cls)).sum().float()
        if union > 0:
            ious.append((inter / union).item())
    return np.mean(ious) if ious else 0.0

def pixel_accuracy(pred, target):
    pred = torch.argmax(pred, dim=1)
    return (pred == target).float().mean().item()

# =========================================================
# Test-Time Augmentation
# =========================================================

def predict_with_tta(model, backbone, img, device, target_size):
    """
    Predict with Test-Time Augmentation
    - Original image
    - Horizontal flip
    Average the predictions
    """
    with torch.no_grad():
        # Original prediction
        feats = backbone.forward_features(img)["x_norm_patchtokens"]
        logits_orig = model(feats)
        logits_orig = F.interpolate(logits_orig, size=target_size, mode="bilinear", align_corners=False)
        
        # Flipped prediction
        img_flip = torch.flip(img, dims=[3])  # Horizontal flip
        feats_flip = backbone.forward_features(img_flip)["x_norm_patchtokens"]
        logits_flip = model(feats_flip)
        logits_flip = F.interpolate(logits_flip, size=target_size, mode="bilinear", align_corners=False)
        logits_flip = torch.flip(logits_flip, dims=[3])  # Flip back
        
        # Average predictions
        logits = (logits_orig + logits_flip) / 2.0
        
    return logits

# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="segmentation_head.pth")
    parser.add_argument("--data_dir", type=str, default="Offroad_Segmentation_testImages")
    parser.add_argument("--save_dir", type=str, default="predictions_tta")
    parser.add_argument("--use_tta", action="store_true", help="Use Test-Time Augmentation")
    args = parser.parse_args()

    comp_dir = os.path.join(args.save_dir, "comparisons")
    os.makedirs(comp_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Test-Time Augmentation: {'ENABLED' if args.use_tta else 'DISABLED'}")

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

    print("Loading DINOv2-Base backbone...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg").to(device)
    backbone.eval()

    with torch.no_grad():
        sample, _, _, _ = dataset[0]
        embed_dim = backbone.forward_features(sample.unsqueeze(0).to(device))["x_norm_patchtokens"].shape[2]
    
    print(f"Embedding dimension: {embed_dim}")

    print(f"Loading model from {args.model_path}...")
    model = SegmentationHeadConvNeXt(embed_dim, n_classes, IMG_W // 14, IMG_H // 14).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Model loaded successfully!")

    ious, accs = [], []

    print("\nRunning evaluation...")
    for idx, (img, mask, name, orig) in enumerate(tqdm(loader, desc="Testing")):
        img, mask = img.to(device), mask.to(device)

        if args.use_tta:
            logits = predict_with_tta(model, backbone, img, device, mask.shape[-2:])
        else:
            with torch.no_grad():
                feats = backbone.forward_features(img)["x_norm_patchtokens"]
                logits = model(feats)
                logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)

        ious.append(compute_iou(logits, mask))
        accs.append(pixel_accuracy(logits, mask))

        # Save first 10 comparisons
        if idx < 10:
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
            gt = mask.cpu().numpy()[0]

            fig, axs = plt.subplots(1, 3, figsize=(15, 4))
            axs[0].imshow(orig[0])
            axs[0].set_title("Original")
            axs[0].axis("off")
            
            axs[1].imshow(colorize(gt))
            axs[1].set_title("Ground Truth")
            axs[1].axis("off")
            
            axs[2].imshow(colorize(pred))
            axs[2].set_title("Prediction" + (" (TTA)" if args.use_tta else ""))
            axs[2].axis("off")

            plt.suptitle(f"Sample: {name[0]}")
            plt.tight_layout()
            plt.savefig(f"{comp_dir}/sample_{idx:04d}.png", dpi=150, bbox_inches="tight")
            plt.close()

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Mean IoU:          {np.mean(ious):.4f}")
    print(f"Pixel Accuracy:    {np.mean(accs)*100:.2f}%")
    print("="*60)
    
    # Save results
    with open(os.path.join(args.save_dir, "results.txt"), "w") as f:
        f.write(f"Test-Time Augmentation: {'ENABLED' if args.use_tta else 'DISABLED'}\n")
        f.write(f"Mean IoU: {np.mean(ious):.4f}\n")
        f.write(f"Pixel Accuracy: {np.mean(accs)*100:.2f}%\n")
    
    print(f"\nResults saved to {args.save_dir}/")

if __name__ == "__main__":
    main()
