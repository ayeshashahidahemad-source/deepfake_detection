# Deepfake Detection System

A deep learning system that detects whether a video is real or deepfake by analyzing both facial appearance and motion across video frames using a CNN-LSTM model.

## Features

- **CNN-LSTM Architecture**: Combines Convolutional Neural Networks (CNN) for spatial feature extraction (facial appearance) with Long Short-Term Memory (LSTM) networks for temporal modeling (motion patterns)
- **Dual Analysis**: Analyzes both:
  - **Facial Appearance**: Uses ResNet18 backbone to extract spatial features from face crops
  - **Motion Patterns**: Computes optical flow between frames to capture temporal dynamics
- **Robust Preprocessing**: Automatic face detection and cropping with fallback mechanisms
- **End-to-End Training**: Complete training pipeline with validation, metrics, and model checkpointing

## Architecture

The model consists of:

1. **CNN Backbone (ResNet18)**: Extracts spatial features from each frame
2. **Optical Flow CNN**: Processes motion information between consecutive frames
3. **Feature Fusion**: Combines appearance and motion features
4. **Bidirectional LSTM**: Models temporal dependencies across frames
5. **Classifier**: Final fully connected layers for binary classification (Real/Fake)

## Installation

1. Clone or navigate to this directory:
```bash
cd deepfake_detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note**: For `dlib` and `face-recognition`, you may need additional system dependencies:
- On macOS: `brew install cmake`
- On Ubuntu: `sudo apt-get install cmake libopenblas-dev liblapack-dev`

## Data Organization

Organize your data in the following structure:

```
data/
├── train/
│   ├── real/          # Real videos
│   │   ├── video1.mp4
│   │   └── video2.mp4
│   └── fake/          # Deepfake videos
│       ├── video1.mp4
│       └── video2.mp4
└── val/
    ├── real/
    │   └── ...
    └── fake/
        └── ...
```

Supported video formats: `.mp4`, `.avi`

## Training

### Standard Training (85-95% accuracy)

Train the model using the training script:

```bash
python scripts/train_model.py \
    --data_dir ./data \
    --epochs 50 \
    --batch_size 8 \
    --lr 0.001 \
    --hidden_size 128 \
    --num_layers 2 \
    --dropout 0.3 \
    --max_frames 30 \
    --use_optical_flow \
    --save_dir ./models \
    --log_dir ./logs
```

### Advanced Training (99%+ accuracy target)

For maximum accuracy, use the advanced training script with enhanced architecture and techniques:

```bash
python scripts/train_advanced.py \
    --data_dir ./data \
    --epochs 100 \
    --batch_size 4 \
    --lr 0.0001 \
    --hidden_size 256 \
    --num_layers 3 \
    --dropout 0.4 \
    --use_optical_flow \
    --use_attention \
    --use_focal_loss \
    --use_mixup \
    --patience 15
```

**Key differences:**
- ResNet50 backbone (vs ResNet18)
- 3-layer LSTM with attention mechanism
- Focal loss and mixup augmentation
- Advanced learning rate scheduling
- Early stopping

See `HIGH_ACCURACY_GUIDE.md` for detailed instructions on achieving 99%+ accuracy.
```

### Training Arguments

- `--data_dir`: Directory containing train/val splits
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 8)
- `--lr`: Learning rate (default: 0.001)
- `--hidden_size`: LSTM hidden size (default: 128)
- `--num_layers`: Number of LSTM layers (default: 2)
- `--dropout`: Dropout rate (default: 0.3)
- `--max_frames`: Maximum frames per video (default: 30)
- `--use_optical_flow`: Enable optical flow features
- `--save_dir`: Directory to save models (default: ./models)
- `--log_dir`: Directory for TensorBoard logs (default: ./logs)

### Monitoring Training

View training progress with TensorBoard:

```bash
tensorboard --logdir ./logs
```

## Inference

Predict whether a video is real or deepfake:

```bash
python scripts/predict.py \
    --model_path ./models/best_model.pth \
    --video_path path/to/video.mp4 \
    --device auto \
    --max_frames 30
```

### Inference Arguments

- `--model_path`: Path to trained model checkpoint
- `--video_path`: Path to video file to analyze
- `--device`: Device to use ('auto', 'cuda', or 'cpu')
- `--max_frames`: Maximum frames to process (default: 30)

### Example Output

```
==================================================
PREDICTION RESULTS
==================================================
Video: path/to/video.mp4
Prediction: Fake
Confidence: 0.9234
Probabilities:
  Real: 0.0766
  Fake: 0.9234
Preprocessing Success: True
==================================================
```

## Testing

Run the test suite to verify the system works correctly:

```bash
python run_tests.py
```

This will test:
- Model architecture and forward pass
- Video preprocessing pipeline
- Face detection
- Optical flow computation

Individual tests can be run:
```bash
python tests/test_model.py
python tests/test_preprocessing.py
```

## Demo

Run the interactive demo to see the system in action:

```bash
python demo.py
```

This demonstrates:
- Model architecture details
- Preprocessing pipeline
- Complete workflow

## Usage as Python Module

You can also use the system programmatically:

```python
from src.model import CNNLSTMDeepfakeDetector
from src.preprocessing import VideoPreprocessor
from src.inference import predict_video

# Predict a video
result = predict_video(
    model_path='./models/best_model.pth',
    video_path='./data/test_video.mp4',
    use_optical_flow=True
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Model Details

### Input Processing
- Videos are processed frame by frame
- Faces are detected using Haar cascades
- Face regions are cropped and resized to 224x224
- Up to 30 frames are sampled per video

### Feature Extraction
- **Appearance**: ResNet18 extracts 512-dimensional features per frame
- **Motion**: Optical flow CNN extracts 128-dimensional features per frame pair
- Combined features: 640 dimensions per frame

### Temporal Modeling
- Bidirectional LSTM with 128 hidden units per direction
- 2 LSTM layers with dropout (0.3)
- Final hidden state used for classification

### Output
- Binary classification: Real (0) or Fake (1)
- Softmax probabilities for both classes

## Performance Considerations

- **GPU Recommended**: Training and inference are much faster on GPU
- **Memory**: Batch size may need adjustment based on available GPU memory
- **Preprocessing**: Face detection can be slow; consider preprocessing videos in advance
- **Frame Sampling**: Adjust `max_frames` based on video length and computational resources

## Troubleshooting

### Face Detection Issues
If face detection fails frequently:
- Ensure videos contain clear frontal faces
- Try adjusting face detection parameters in `preprocessing.py`
- Consider using more robust face detection (MTCNN, RetinaFace)

### CUDA Out of Memory
- Reduce batch size
- Reduce `max_frames`
- Use gradient accumulation

### Missing Dependencies
- Install system dependencies for `dlib` (cmake, openblas, lapack)
- For face-recognition, ensure dlib is properly installed first

## Future Improvements

- Support for more video formats
- Advanced face detection (MTCNN, RetinaFace)
- Data augmentation techniques
- Ensemble methods
- Real-time video processing
- Attention mechanisms for better temporal modeling

## License

This project is provided as-is for educational and research purposes.
