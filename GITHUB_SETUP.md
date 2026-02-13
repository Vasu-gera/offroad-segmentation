# GitHub Setup Guide

## Step-by-Step Instructions to Push to GitHub

### Prerequisites
1. **GitHub Account**: Create one at https://github.com if you don't have one
2. **Git Installed**: Download from https://git-scm.com/downloads

---

## Option 1: Using GitHub Desktop (Easiest)

### Step 1: Install GitHub Desktop
- Download from: https://desktop.github.com/
- Install and sign in with your GitHub account

### Step 2: Add Your Project
1. Open GitHub Desktop
2. Click **File** → **Add Local Repository**
3. Browse to: `C:\Users\vasug\OneDrive\Desktop\Offroad_Segmentation_Scripts`
4. Click **Add Repository**

### Step 3: Create Repository on GitHub
1. Click **Publish repository** button
2. Set repository name: `offroad-segmentation`
3. Add description: "AI-powered semantic segmentation for autonomous off-road navigation"
4. **Uncheck** "Keep this code private" (or keep checked if you want it private)
5. Click **Publish repository**

### Step 4: Done!
Your code is now on GitHub! 🎉

---

## Option 2: Using Command Line (Advanced)

### Step 1: Open PowerShell
```powershell
cd C:\Users\vasug\OneDrive\Desktop\Offroad_Segmentation_Scripts
```

### Step 2: Initialize Git Repository
```powershell
git init
git add .
git commit -m "Initial commit: Off-road semantic segmentation project"
```

### Step 3: Create Repository on GitHub
1. Go to https://github.com/new
2. Repository name: `offroad-segmentation`
3. Description: "AI-powered semantic segmentation for autonomous off-road navigation"
4. Choose Public or Private
5. **DO NOT** initialize with README (we already have one)
6. Click **Create repository**

### Step 4: Connect and Push
```powershell
# Replace YOUR_USERNAME with your GitHub username
git remote add origin https://github.com/YOUR_USERNAME/offroad-segmentation.git
git branch -M main
git push -u origin main
```

### Step 5: Enter Credentials
- Username: Your GitHub username
- Password: Use **Personal Access Token** (not your password)
  - Create token at: https://github.com/settings/tokens
  - Select scopes: `repo` (full control)

---

## Important Notes

### What Will Be Uploaded (Small Files Only)
✅ **Code Files** (~50KB):
- `train_final.py`
- `test_final.py`
- `test_base_model.py`
- `test_tta.py`
- `gen_augmenter*.py`

✅ **Documentation** (~35KB):
- `README.md`
- `final_report.md`
- `model_comparison.md`
- `newRequirements.txt`

### What Will NOT Be Uploaded (Too Large)
❌ **Datasets** (~10GB):
- `Offroad_Segmentation_Training_Dataset/`
- `Offroad_Segmentation_testImages/`
- `synthetic_diverse_500/`
- `synthetic_ultra_diverse_300/`

❌ **Model Files** (~115MB):
- `segmentation_head_final.pth`
- `MODELS TRAINED/`

❌ **Results**:
- `predictions_final/`

### Why Exclude Large Files?
- GitHub has a 100MB file size limit
- Repository size should be < 1GB
- Large files slow down cloning

---

## Hosting Large Files (Optional)

### Option A: Git LFS (Large File Storage)
```powershell
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.pth"
git add .gitattributes
git commit -m "Add Git LFS tracking"
git push
```

**Limits**: 1GB storage free, 1GB bandwidth/month

### Option B: External Hosting
Upload large files to:
- **Google Drive**: Share link in README
- **Hugging Face**: https://huggingface.co/models
- **Kaggle Datasets**: https://www.kaggle.com/datasets
- **OneDrive**: Already there!

Add download links to README:
```markdown
## Download Model & Data

- **Final Model**: [Download from Google Drive](YOUR_LINK)
- **Datasets**: [Download from Kaggle](YOUR_LINK)
```

---

## After Pushing to GitHub

### Update README with GitHub Badge
Add to top of README.md:
```markdown
# Off-Road Semantic Segmentation

[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue)](https://github.com/YOUR_USERNAME/offroad-segmentation)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org/)
```

### Add Topics/Tags
On GitHub repository page:
- Click ⚙️ Settings icon next to "About"
- Add topics: `deep-learning`, `semantic-segmentation`, `autonomous-driving`, `pytorch`, `computer-vision`

### Enable GitHub Pages (Optional)
Host your documentation:
1. Go to Settings → Pages
2. Source: Deploy from branch `main`
3. Folder: `/docs` or `/ (root)`
4. Your docs will be at: `https://YOUR_USERNAME.github.io/offroad-segmentation`

---

## Troubleshooting

### Error: "remote origin already exists"
```powershell
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/offroad-segmentation.git
```

### Error: "failed to push some refs"
```powershell
git pull origin main --allow-unrelated-histories
git push -u origin main
```

### Error: "file too large"
- Check `.gitignore` is working
- Remove large files: `git rm --cached filename`
- Use Git LFS for model files

---

## Quick Commands Reference

```powershell
# Check status
git status

# Add all files
git add .

# Commit changes
git commit -m "Your message"

# Push to GitHub
git push

# Pull latest changes
git pull

# View remote URL
git remote -v
```

---

## Next Steps After Upload

1. ✅ Add repository description on GitHub
2. ✅ Add topics/tags for discoverability
3. ✅ Star your own repository
4. ✅ Share link with team/competition judges
5. ✅ Add license (MIT recommended)
6. ✅ Create releases for model versions

---

**Your repository will be at:**
`https://github.com/YOUR_USERNAME/offroad-segmentation`

Good luck! 🚀
