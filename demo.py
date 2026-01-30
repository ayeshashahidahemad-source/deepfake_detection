#!/usr/bin/env python3
"""
Demo script showing the deepfake detection system capabilities.
"""

import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.model import CNNLSTMDeepfakeDetector
from src.preprocessing import VideoPreprocessor


def demo_model_architecture():
    """Demonstrate the model architecture."""
    print("="*60)
    print("DEMO: Model Architecture")
    print("="*60)
    
    # Create model
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=True
    )
    
    print("\nModel Components:")
    print("-" * 60)
    print("1. CNN Backbone: ResNet18 (for appearance features)")
    print("2. Optical Flow CNN: 3-layer CNN (for motion features)")
    print("3. Feature Fusion: Concatenates appearance + motion")
    print("4. Bidirectional LSTM: 2 layers, 128 hidden units")
    print("5. Classifier: 3-layer MLP with dropout")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size (approx): {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    # Test forward pass
    print("\nTesting Forward Pass:")
    print("-" * 60)
    
    batch_size = 1
    num_frames = 30
    frames = torch.randn(batch_size, num_frames, 3, 224, 224)
    optical_flows = torch.randn(batch_size, num_frames - 1, 224, 224, 2)
    
    print(f"  Input frames: {frames.shape}")
    print(f"  Optical flows: {optical_flows.shape}")
    
    model.eval()
    with torch.no_grad():
        output = model(frames, optical_flows)
        probs = torch.softmax(output, dim=1)
    
    print(f"  Output logits: {output.shape}")
    print(f"  Probabilities: Real={probs[0,0]:.4f}, Fake={probs[0,1]:.4f}")
    
    print("\n✓ Model architecture demo completed!")


def demo_preprocessing():
    """Demonstrate preprocessing capabilities."""
    print("\n" + "="*60)
    print("DEMO: Video Preprocessing")
    print("="*60)
    
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30
    )
    
    print("\nPreprocessing Pipeline:")
    print("-" * 60)
    print("1. Extract frames from video (sample up to 30 frames)")
    print("2. Detect faces in each frame using Haar cascades")
    print("3. Crop and resize face regions to 224x224")
    print("4. Normalize pixel values to [0, 1]")
    print("5. Compute optical flow between consecutive frames")
    
    print(f"\nPreprocessor Configuration:")
    print(f"  Target size: {preprocessor.target_size}")
    print(f"  Max frames: {preprocessor.max_frames}")
    print(f"  Face cascade: Loaded")
    
    print("\nNote: To test with actual videos, use:")
    print("  python scripts/predict.py --model_path <model> --video_path <video>")


def demo_workflow():
    """Demonstrate the complete workflow."""
    print("\n" + "="*60)
    print("DEMO: Complete Workflow")
    print("="*60)
    
    print("\nTraining Workflow:")
    print("-" * 60)
    print("1. Organize videos in data/train/real/ and data/train/fake/")
    print("2. Run: python scripts/train_model.py --data_dir ./data")
    print("3. Monitor training with: tensorboard --logdir ./logs")
    print("4. Best model saved to: ./models/best_model.pth")
    
    print("\nInference Workflow:")
    print("-" * 60)
    print("1. Load trained model")
    print("2. Preprocess video (extract frames, detect faces)")
    print("3. Compute optical flow")
    print("4. Extract features with CNN")
    print("5. Model temporal patterns with LSTM")
    print("6. Classify as Real or Fake")
    
    print("\nPython API Example:")
    print("-" * 60)
    print("""
from src.inference import predict_video

result = predict_video(
    model_path='./models/best_model.pth',
    video_path='./data/test_video.mp4'
)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
""")


def main():
    """Run all demos."""
    print("\n" + "="*60)
    print("Deepfake Detection System - Interactive Demo")
    print("="*60)
    
    try:
        demo_model_architecture()
        demo_preprocessing()
        demo_workflow()
        
        print("\n" + "="*60)
        print("Demo completed successfully!")
        print("="*60)
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run tests: python run_tests.py")
        print("3. Prepare your video dataset")
        print("4. Train the model: python scripts/train_model.py --data_dir ./data")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
