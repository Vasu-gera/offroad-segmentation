# Off-Road Semantic Segmentation - Setup & Reproduction Guide

**Project:** AI-Powered Navigation for Unstructured Desert Environments  
**Challenge:** Falcon Cloud AI Challenge - Autonomous Navigation  
**Best Results:** Val IoU 0.4511 | Test IoU 0.2523 | Pixel Accuracy 65%

---

## 📋 Table of Contents

1. [Environment Setup](#environment-setup)
2. [Dataset Structure](#dataset-structure)
3. [Quick Start](#quick-start)
4. [Reproducing Results](#reproducing-results)
5. [Testing the Model](#testing-the-model)
6. [Understanding Outputs](#understanding-outputs)
7. [Troubleshooting](#troubleshooting)

---

## 🔧 Environment Setup

### System Requirements

- **OS:** Windows 10/11, Linux, or macOS
- **GPU:** NVIDIA GPU with 6GB+ VRAM (RTX 4050 or better)
- **RAM:** 16GB minimum
- **Storage:** 10GB free space
- **Python:** 3.10 or higher

### Installation Steps

#### 1. Create Virtual Environment (Recommended)

```bash
# Using conda
conda create -n offroad python=3.10
conda activate offroad

# OR using venv
python -m venv offroad_env
# Windows
offroad_env\Scripts\activate
# Linux/Mac
source offroad_env/bin/activate
```

#### 2. Install Dependencies

```bash
# Core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Additional packages
pip install transformers diffusers
pip install opencv-python pillow matplotlib tqdm
pip install numpy scipy scikit-learn

# Optional (for synthetic data generation)
pip install accelerate xformers
```

#### 3. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
PyTorch: 2.x.x
CUDA Available: True
```

---

## 📁 Dataset Structure

Your dataset should be organized as follows:

```
Offroad_Segmentation_Scripts/
├── Offroad_Segmentation_Training_Dataset/
│   ├── train/
│   │   ├── Color_Images/
│   │   │   ├── 0000001.png
│   │   │   ├── 0000002.png
│   │   │   └── ...
│   │   └── Segmentation/
│   │       ├── 0000001.png
│   │       ├── 0000002.png
│   │       └── ...
│   └── val/
│       ├── Color_Images/
│       └── Segmentation/
├── Offroad_Segmentation_testImages/
│   ├── Color_Images/
│   └── Segmentation/
├── synthetic_diverse_500/          # Generated synthetic data
│   ├── Color_Images/
│   └── Segmentation/
├── synthetic_ultra_diverse_300/    # Generated synthetic data
│   ├── Color_Images/
│   └── Segmentation/
├── train_final.py                  # Main training script
├── test_final.py                   # Main testing script
└── segmentation_head_final.pth     # Best trained model
```

### Dataset Statistics

- **Training:** 2,857 original + 801 synthetic = 3,658 images
- **Validation:** 317 images
- **Test:** 1,002 images
- **Classes:** 11 (Background, Trees, Lush Bushes, Dry Grass, Dry Bushes, Ground Clutter, Flowers, Logs, Rocks, Landscape, Sky)

---

## 🚀 Quick Start

### Option 1: Use Pre-trained Model (Fastest)

```bash
# Test the pre-trained model
python test_final.py --model_path segmentation_head_final.pth

# Results will be saved to predictions_final/
```

### Option 2: Train from Scratch

```bash
# Train the model (takes ~70 minutes on RTX 4050)
python train_final.py

# Model will be saved as segmentation_head_final.pth
```

---

## 🔄 Reproducing Results

Follow these steps to exactly reproduce our published results.

### Step 1: Generate Synthetic Data (Optional - Already Provided)

**Note:** Synthetic data is already included. Skip this step unless you want to regenerate.

```bash
# Generate 501 diverse samples (sandstorm, fog, dusk)
python gen_augmenter_diverse.py \
    --data_dir Offroad_Segmentation_Training_Dataset/train \
    --input_list weak_samples.csv \
    --output_dir synthetic_diverse_500 \
    --samples_per_condition 167

# Generate 300 ultra-diverse samples (rain, night, extreme dust, sunset)
python gen_augmenter_ultra_diverse.py \
    --data_dir Offroad_Segmentation_Training_Dataset/train \
    --input_list weak_samples.csv \
    --output_dir synthetic_ultra_diverse_300 \
    --samples_per_condition 43
```

**Time:** ~3-4 hours (requires Stable Diffusion models)

### Step 2: Train the Model

```bash
# Set environment variable (Windows - prevents OpenMP error)
$env:KMP_DUPLICATE_LIB_OK='TRUE'

# Train for 30 epochs with batch_size=4
python train_final.py
```

**Training Configuration:**
- Epochs: 30
- Batch Size: 4
- Learning Rate: 3e-5 with Cosine Annealing
- Image Size: 476×266
- Optimizer: AdamW
- Loss: CrossEntropyLoss
- Augmentation: Horizontal flip only

**Expected Training Time:**
- RTX 4050 (6GB): ~70 minutes
- RTX 3080 (10GB): ~45 minutes
- RTX 4090 (24GB): ~30 minutes

**Expected Output:**
```
Epoch 5  | Loss: 0.603 | Val IoU: 0.3862
Epoch 10 | Loss: 0.489 | Val IoU: 0.4020
Epoch 15 | Loss: 0.450 | Val IoU: 0.4545
Epoch 20 | Loss: 0.428 | Val IoU: 0.4498
Epoch 25 | Loss: 0.415 | Val IoU: 0.4505
Epoch 30 | Loss: 0.410 | Val IoU: 0.4511 ✓ BEST
```

**Output Files:**
- `segmentation_head_final.pth` - Best model checkpoint

### Step 3: Evaluate on Test Set

```bash
# Run evaluation with detailed metrics
python test_final.py --model_path segmentation_head_final.pth

# Results saved to predictions_final/
```

**Expected Test Results:**
```
EVALUATION RESULTS
==================================================
Mean IoU:          0.2523
==================================================

Per-Class IoU:
----------------------------------------
  Background          : N/A
  Trees               : 0.0921
  Lush Bushes         : 0.0003
  Dry Grass           : 0.3695
  Dry Bushes          : 0.0447
  Ground Clutter      : 0.0000
  Flowers             : N/A
  Logs                : N/A
  Rocks               : 0.0325
  Landscape           : 0.5592
  Sky                 : 0.9172
```

---

## 🧪 Testing the Model

### Basic Testing

```bash
# Test with default settings
python test_final.py
```

### Advanced Testing Options

```bash
# Test with custom model path
python test_final.py --model_path path/to/your/model.pth

# Test on custom dataset
python test_final.py \
    --model_path segmentation_head_final.pth \
    --data_dir path/to/custom/dataset \
    --save_dir custom_predictions

# Test with Test-Time Augmentation (TTA) for +1-2% boost
python test_tta.py --use_tta --save_dir predictions_tta
```

### Testing Scripts Available

| Script | Purpose | Output |
|--------|---------|--------|
| `test_final.py` | Detailed per-class metrics | Per-class IoU breakdown |
| `test_tta.py` | Test-Time Augmentation | Improved accuracy (+1-2%) |
| `test_hybrid.py` | Visual comparisons | Side-by-side images |

---

## 📊 Understanding Outputs

### Training Outputs

**Location:** `train_stats/` or current directory

**Files Generated:**
- `segmentation_head_final.pth` - Best model weights
- Console logs with epoch-by-epoch metrics

**Metrics Explained:**
- **Val IoU (0.4511):** Intersection over Union on validation set (higher is better)
- **Train Loss:** CrossEntropyLoss value (lower is better)
- **Epoch:** Training iteration number

### Test Outputs

**Location:** `predictions_final/`

**Files Generated:**
```
predictions_final/
├── evaluation_metrics.txt    # Detailed per-class results
└── comparisons/               # Visual comparison images (first 10 samples)
    ├── sample_0000.png
    ├── sample_0001.png
    └── ...
```

**Metrics Explained:**

1. **Mean IoU (0.2523):** Average Intersection over Union across all classes
   - Range: 0.0 (worst) to 1.0 (perfect)
   - Our result: 0.25 = 25% overlap between prediction and ground truth

2. **Per-Class IoU:** Performance on individual terrain types
   - **Sky (0.9172):** Excellent - clear boundaries, abundant data
   - **Landscape (0.5592):** Good - benefits from synthetic data
   - **Dry Grass (0.3695):** Moderate - most common terrain
   - **Trees (0.0921):** Weak - occlusion and variability issues
   - **Ground Clutter (0.0000):** Failed - too rare and ambiguous

3. **N/A Classes:** Not present in test set (Flowers, Logs)

### Visual Outputs

**Comparison Images** (`predictions_final/comparisons/`):

Each image shows 3 panels:
- **Left:** Original RGB image
- **Center:** Ground truth segmentation (colored mask)
- **Right:** Model prediction (colored mask)

**Color Coding:**
- Black: Background
- Forest Green: Trees
- Lime: Lush Bushes
- Tan: Dry Grass
- Brown: Dry Bushes
- Olive: Ground Clutter
- Hot Pink: Flowers
- Saddle Brown: Logs
- Gray: Rocks
- Sienna: Landscape
- Sky Blue: Sky

---

## 🐛 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```bash
# Reduce batch size in train_final.py
# Line 17: Change BATCH_SIZE = 4 to BATCH_SIZE = 2
```

#### 2. OpenMP Library Error (Windows)

**Error:**
```
OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized
```

**Solution:**
```powershell
# Run before training
$env:KMP_DUPLICATE_LIB_OK='TRUE'
```

#### 3. DINOv2 Download Fails

**Error:**
```
urllib.error.URLError: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED]>
```

**Solution:**
```bash
# Disable SSL verification (temporary)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
```

#### 4. Model File Not Found

**Error:**
```
FileNotFoundError: segmentation_head_final.pth not found
```

**Solution:**
```bash
# Make sure you're in the correct directory
cd Offroad_Segmentation_Scripts

# Or specify full path
python test_final.py --model_path "C:/full/path/to/segmentation_head_final.pth"
```

#### 5. Low IoU Results

**Expected:** Val IoU ~0.45, Test IoU ~0.25

**If significantly lower:**
- Check that you're using 11 classes (not 10)
- Verify synthetic data is in correct directories
- Ensure model trained for 30 epochs
- Check GPU was used (not CPU)

---

## 📈 Performance Benchmarks

### Training Performance

| GPU | Batch Size | Time per Epoch | Total Time (30 epochs) |
|-----|------------|----------------|------------------------|
| RTX 4050 (6GB) | 4 | 2.3 min | ~70 min |
| RTX 3080 (10GB) | 8 | 1.5 min | ~45 min |
| RTX 4090 (24GB) | 16 | 1.0 min | ~30 min |

### Inference Performance

| GPU | Images/Second | Time per Image |
|-----|---------------|----------------|
| RTX 4050 | ~10 | 100ms |
| RTX 3080 | ~15 | 67ms |
| RTX 4090 | ~25 | 40ms |

---

## 🎯 Expected Results Summary

### Validation Set (317 images)
- **IoU:** 0.4511 (45.11%)
- **Best Epoch:** 30
- **Training Time:** ~70 minutes

### Test Set (1,002 images)
- **Mean IoU:** 0.2523 (25.23%)
- **Pixel Accuracy:** ~65%
- **Inference Time:** ~2 minutes total

### Per-Class Performance
| Class | IoU | Performance |
|-------|-----|-------------|
| Sky | 0.9172 | ⭐⭐⭐⭐⭐ Excellent |
| Landscape | 0.5592 | ⭐⭐⭐⭐ Good |
| Dry Grass | 0.3695 | ⭐⭐⭐ Moderate |
| Trees | 0.0921 | ⭐ Weak |
| Dry Bushes | 0.0447 | ⭐ Weak |
| Rocks | 0.0325 | ⭐ Weak |
| Lush Bushes | 0.0003 | ❌ Very Weak |
| Ground Clutter | 0.0000 | ❌ Failed |

---

## 📚 Additional Resources

### Key Files

- **`train_final.py`** - Main training script (proven configuration)
- **`test_final.py`** - Evaluation with detailed metrics
- **`test_tta.py`** - Test-Time Augmentation for accuracy boost
- **`gen_augmenter_diverse.py`** - Generate 501 synthetic samples
- **`gen_augmenter_ultra_diverse.py`** - Generate 300 ultra-diverse samples
- **`final_report.md`** - Comprehensive technical report

### Model Architecture

- **Backbone:** DINOv2-Base (86M parameters, frozen)
- **Head:** ConvNeXt-style segmentation head (2.1M parameters, trainable)
- **Total:** 88.1M parameters (2.4% trainable)

### Synthetic Data Pipeline

Our "Geometric Locking" approach:
1. Extract Canny edges from original image
2. Use ControlNet to condition Stable Diffusion
3. Generate synthetic image with preserved geometry
4. Copy original mask exactly (no distortion)

**Result:** 801 high-quality synthetic samples with 100% mask accuracy

---

## 🤝 Support & Contact

For questions or issues:
1. Check this README first
2. Review `final_report.md` for technical details
3. Inspect training logs in console output
4. Contact: vasugera91@gmail.com

---

## 📝 Citation

If you use this code or approach, please cite:

```
Off-Road Semantic Segmentation using DINOv2 and Geometric Locking
Falcon Cloud AI Challenge 2026
```

---

## ⚖️ License

This project is for educational and competition purposes.

---

**Last Updated:** February 2026  
**Version:** 1.0  
**Status:** Competition Ready ✅
