"""
Inference script for deepfake detection.
"""

import torch
import torch.nn.functional as F
import argparse
from pathlib import Path
import numpy as np

from .model import CNNLSTMDeepfakeDetector
from .preprocessing import VideoPreprocessor


def predict_video(model_path: str, video_path: str, device: str = 'auto',
                  use_optical_flow: bool = True, max_frames: int = 30):
    """
    Predict whether a video is real or deepfake.
    
    Args:
        model_path: Path to trained model checkpoint
        video_path: Path to video file
        device: Device to use ('auto', 'cuda', or 'cpu')
        use_optical_flow: Whether to use optical flow
        max_frames: Maximum number of frames to process
        
    Returns:
        Dictionary with prediction results
    """
    # Setup device
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    
    print(f'Using device: {device}')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    args = checkpoint.get('args', None)
    
    if args:
        model = CNNLSTMDeepfakeDetector(
            num_classes=2,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            use_optical_flow=args.use_optical_flow if hasattr(args, 'use_optical_flow') else use_optical_flow
        ).to(device)
    else:
        # Default parameters
        model = CNNLSTMDeepfakeDetector(
            num_classes=2,
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            use_optical_flow=use_optical_flow
        ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Preprocess video
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=max_frames
    )
    
    print(f'Processing video: {video_path}')
    frames, success = preprocessor.preprocess_video(video_path)
    
    if not success:
        print('Warning: Face detection may have failed for some frames')
    
    if frames is None:
        raise ValueError("Failed to preprocess video")
    
    # Convert to tensor: (T, H, W, C) -> (1, T, C, H, W)
    frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    frames_tensor = frames_tensor.unsqueeze(0).to(device)
    
    # Compute optical flow if needed
    optical_flows = None
    if use_optical_flow:
        flows = preprocessor.compute_optical_flow(frames)
        optical_flows = torch.from_numpy(flows).float()
        optical_flows = optical_flows.unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(frames_tensor, optical_flows)
        probs = F.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    
    result = {
        'video_path': video_path,
        'prediction': 'Fake' if pred_class == 1 else 'Real',
        'confidence': confidence,
        'probabilities': {
            'real': probs[0, 0].item(),
            'fake': probs[0, 1].item()
        },
        'preprocessing_success': success
    }
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Predict deepfake in video')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--video_path', type=str, required=True,
                        help='Path to video file')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use')
    parser.add_argument('--max_frames', type=int, default=30,
                        help='Maximum number of frames to process')
    
    args = parser.parse_args()
    
    result = predict_video(
        args.model_path,
        args.video_path,
        device=args.device,
        max_frames=args.max_frames
    )
    
    print('\n' + '='*50)
    print('PREDICTION RESULTS')
    print('='*50)
    print(f"Video: {result['video_path']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Probabilities:")
    print(f"  Real: {result['probabilities']['real']:.4f}")
    print(f"  Fake: {result['probabilities']['fake']:.4f}")
    print(f"Preprocessing Success: {result['preprocessing_success']}")
    print('='*50)


if __name__ == '__main__':
    main()
