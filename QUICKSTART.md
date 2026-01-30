# Quick Start Guide

## Installation

```bash
# Run setup script
./setup.sh

# Or manually install dependencies
pip install -r requirements.txt
```

## Data Preparation

Organize your videos:

```
data/
├── train/
│   ├── real/    # Put real videos here (*.mp4, *.avi)
│   └── fake/    # Put deepfake videos here
└── val/
    ├── real/
    └── fake/
```

## Training

```bash
python scripts/train_model.py \
    --data_dir ./data \
    --epochs 50 \
    --batch_size 8 \
    --use_optical_flow
```

## Inference

```bash
python scripts/predict.py \
    --model_path ./models/best_model.pth \
    --video_path path/to/video.mp4
```

## Python API

```python
from src.inference import predict_video

result = predict_video(
    model_path='./models/best_model.pth',
    video_path='./data/test.mp4'
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Key Features

- **CNN-LSTM Architecture**: Analyzes appearance (CNN) and motion (LSTM)
- **Optical Flow**: Captures temporal dynamics between frames
- **Face Detection**: Automatic face cropping and normalization
- **End-to-End**: Complete training and inference pipeline

## System Requirements

- Python 3.7+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- ~2GB disk space for dependencies

## Troubleshooting

**Face detection fails:**
- Ensure videos have clear frontal faces
- Videos should be well-lit

**Out of memory:**
- Reduce `--batch_size` (try 4 or 2)
- Reduce `--max_frames` (try 20 or 15)

**Slow training:**
- Use GPU if available
- Reduce video resolution or frame count
