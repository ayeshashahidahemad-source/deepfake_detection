#!/usr/bin/env python3
"""
Example usage of the deepfake detection system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.model import CNNLSTMDeepfakeDetector
from src.preprocessing import VideoPreprocessor
from src.inference import predict_video


def example_inference():
    """Example of using the inference function."""
    
    # Example: Predict a video (requires trained model)
    model_path = './models/best_model.pth'
    video_path = './data/test_video.mp4'
    
    print("Example: Predicting video...")
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    print("\nNote: This requires a trained model and video file.")
    print("To train a model, use: python scripts/train_model.py --data_dir ./data")
    print("To predict, use: python scripts/predict.py --model_path <path> --video_path <path>")


def example_preprocessing():
    """Example of using the preprocessor directly."""
    
    print("\nExample: Video Preprocessing")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30
    )
    
    print("Preprocessor initialized with:")
    print(f"  Target size: {preprocessor.target_size}")
    print(f"  Max frames: {preprocessor.max_frames}")
    print("\nTo preprocess a video:")
    print("  frames, success = preprocessor.preprocess_video('path/to/video.mp4')")


def example_model_creation():
    """Example of creating the model."""
    
    print("\nExample: Model Architecture")
    print("=" * 50)
    
    # Create model
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=True
    )
    
    print("Model created with:")
    print(f"  Classes: 2 (Real/Fake)")
    print(f"  LSTM hidden size: 128")
    print(f"  LSTM layers: 2")
    print(f"  Dropout: 0.3")
    print(f"  Optical flow: Enabled")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == '__main__':
    print("Deepfake Detection System - Examples")
    print("=" * 50)
    
    example_model_creation()
    example_preprocessing()
    example_inference()
    
    print("\n" + "=" * 50)
    print("For more information, see README.md")
