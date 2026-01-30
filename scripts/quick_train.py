#!/usr/bin/env python3
"""
Quick training script that can work with minimal data or create a basic model.
"""

import sys
from pathlib import Path
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

def check_data_availability():
    """Check if training data is available."""
    data_dir = Path('data')
    train_dir = data_dir / 'train'
    
    real_videos = []
    fake_videos = []
    
    if (train_dir / 'real').exists():
        real_videos = list((train_dir / 'real').glob('*.mp4')) + list((train_dir / 'real').glob('*.avi'))
    if (train_dir / 'fake').exists():
        fake_videos = list((train_dir / 'fake').glob('*.mp4')) + list((train_dir / 'fake').glob('*.avi'))
    
    return len(real_videos), len(fake_videos), len(real_videos) + len(fake_videos) > 0

def main():
    print("="*60)
    print("Quick Model Training Check")
    print("="*60)
    
    real_count, fake_count, has_data = check_data_availability()
    
    print(f"\nData Status:")
    print(f"  Real videos: {real_count}")
    print(f"  Fake videos: {fake_count}")
    print(f"  Has data: {has_data}")
    
    if has_data and real_count > 0 and fake_count > 0:
        print("\n✓ Training data found!")
        print("\nTo train the model, run:")
        print("  venv/bin/python scripts/train_model.py --data_dir ./data --epochs 20")
        print("\nOr for advanced training:")
        print("  venv/bin/python scripts/train_advanced.py --data_dir ./data --epochs 50")
    else:
        print("\n⚠ No training data found!")
        print("\nTo train a model, you need:")
        print("  1. Create data/train/real/ and data/train/fake/ directories")
        print("  2. Add video files (.mp4 or .avi) to each directory")
        print("  3. Minimum: 20-30 videos per class for basic training")
        print("  4. Recommended: 100+ videos per class for good results")
        print("\nAlternatively, you can:")
        print("  - Download datasets like FaceForensics++")
        print("  - Use publicly available deepfake datasets")
        print("  - Create your own dataset with real videos and deepfake tools")

if __name__ == '__main__':
    main()
