# Git LFS Setup for Model Files

## Quick Setup Commands

Run these in PowerShell (in your project directory):

```powershell
# 1. Install Git LFS (if not already installed)
git lfs install

# 2. Track the final model file with Git LFS
git lfs track "segmentation_head_final.pth"

# 3. Add the LFS tracking file
git add .gitattributes

# 4. Add all files (including the model)
git add .

# 5. Commit everything
git commit -m "Initial commit: Off-road segmentation project with final model"

# 6. Add remote (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/offroad-segmentation.git

# 7. Push to GitHub
git branch -M main
git push -u origin main
```

## What This Does

- **Git LFS** handles large files (like your 38MB model) efficiently
- Model will be stored separately but accessible via GitHub
- Free tier: 1GB storage, 1GB bandwidth/month (plenty for this project)

## File Sizes Being Uploaded

✅ **With Git LFS:**
- Code & docs: ~100KB
- Model file: 38MB (via LFS)
- **Total repository: ~100KB** (model stored separately)

✅ **What's Included:**
- `segmentation_head_final.pth` (38MB) ← **Now included!**
- All Python scripts
- Documentation (README, reports)
- Requirements

❌ **Still Excluded (too large):**
- Datasets (~10GB)
- Old models in MODELS TRAINED/
- Predictions

## If Git LFS Not Installed

Download from: https://git-lfs.github.com/

Or install via Chocolatey:
```powershell
choco install git-lfs
```

## Alternative: Without Git LFS

If you don't want to use Git LFS, you can:

1. Upload model to Google Drive/OneDrive
2. Add download link to README
3. Keep `.gitignore` excluding `*.pth`

But **Git LFS is recommended** for reproducibility!
