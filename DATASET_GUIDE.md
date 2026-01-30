# Dataset Guide - Getting Training Data

To train a model that gives proper predictions, you need training data. Here are several options:

## Option 1: Download Public Datasets

### FaceForensics++ (Recommended)
- **Size**: ~1.4 TB
- **Videos**: ~1000 real, ~4000 fake
- **Link**: https://github.com/ondyari/FaceForensics
- **Download**: 
  ```bash
  # Install FaceForensics tools
  pip install faceforensics
  # Follow their download instructions
  ```

### DFDC (Facebook Deepfake Detection Challenge)
- **Size**: ~470 GB
- **Videos**: Large dataset with real and fake videos
- **Link**: https://www.kaggle.com/c/deepfake-detection-challenge
- **Note**: Requires Kaggle account

### Celeb-DF
- **Size**: ~7 GB
- **Videos**: ~590 real, ~5639 fake
- **Link**: https://github.com/yuezunli/celeb-deepfakeforensics

## Option 2: Create Your Own Dataset

### Step 1: Collect Real Videos
- Record or download real videos with faces
- Minimum: 50-100 videos
- Recommended: 200+ videos
- Format: MP4 or AVI
- Resolution: 480p minimum, 720p+ preferred

### Step 2: Create Deepfakes
Use deepfake tools to create fake videos:

**Tools:**
- **DeepFaceLab**: https://github.com/iperov/DeepFaceLab
- **FaceSwap**: https://github.com/deepfakes/faceswap
- **First Order Model**: https://github.com/AliaksandrSiarohin/first-order-model

### Step 3: Organize Data
```
data/
├── train/
│   ├── real/    # Put real videos here
│   └── fake/    # Put deepfake videos here
└── val/
    ├── real/    # Validation real videos (20% of total)
    └── fake/    # Validation fake videos (20% of total)
```

## Option 3: Quick Start with Minimal Data

For testing purposes, you can start with just 20-30 videos per class:

```bash
# Create directories
mkdir -p data/train/real data/train/fake
mkdir -p data/val/real data/val/fake

# Add your videos
# Copy 20-30 real videos to data/train/real/
# Copy 20-30 fake videos to data/train/fake/
# Copy 5-10 videos to val/real/ and val/fake/
```

Then train:
```bash
venv/bin/python scripts/train_model.py --data_dir ./data --epochs 20
```

## Option 4: Use Sample Videos

If you have any video files, you can:

1. **For Real Videos**: Use any video with clear faces
2. **For Fake Videos**: 
   - Use deepfake generation tools
   - Or download sample deepfakes from research datasets
   - Or use the demo mode until you have data

## Quick Dataset Setup Script

```bash
# Create the directory structure
mkdir -p data/{train,val}/{real,fake}

# Then add your video files to the appropriate directories
# Example:
# cp /path/to/real/videos/*.mp4 data/train/real/
# cp /path/to/fake/videos/*.mp4 data/train/fake/
```

## Dataset Requirements

### Minimum (for basic training):
- **20-30 videos per class** (real and fake)
- **Total: 40-60 videos**
- **Quality: 480p minimum**

### Recommended (for good results):
- **100+ videos per class**
- **Total: 200+ videos**
- **Quality: 720p+**
- **Diverse: Different people, lighting, backgrounds**

### For 99% Accuracy:
- **500-1000 videos per class**
- **Total: 1000-2000 videos**
- **Quality: 720p-1080p**
- **Very diverse dataset**

## Video Requirements

- **Format**: MP4, AVI (most common)
- **Resolution**: 480p minimum, 720p+ preferred
- **Duration**: 5-30 seconds per video
- **Content**: Clear frontal faces
- **Lighting**: Good lighting conditions
- **Stability**: Minimal camera shake

## After Getting Data

Once you have your dataset organized:

```bash
# Train standard model
venv/bin/python scripts/train_model.py --data_dir ./data --epochs 50

# Or train advanced model for 99% accuracy
venv/bin/python scripts/train_advanced.py --data_dir ./data --epochs 100 --use_optical_flow --use_attention
```

## Need Help?

- Check `README.md` for training instructions
- See `HIGH_ACCURACY_GUIDE.md` for advanced training
- The model is ready - you just need data to train it!
