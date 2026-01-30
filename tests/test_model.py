"""
Test script for model architecture.
"""

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import CNNLSTMDeepfakeDetector


def test_model_forward():
    """Test model forward pass with dummy data."""
    print("Testing CNN-LSTM Model...")
    print("=" * 50)
    
    # Create model
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=True
    )
    
    # Create dummy input
    batch_size = 2
    num_frames = 30
    channels = 3
    height, width = 224, 224
    
    frames = torch.randn(batch_size, num_frames, channels, height, width)
    
    # Create dummy optical flow
    flow_frames = num_frames - 1
    flow_height, flow_width = 224, 224
    optical_flows = torch.randn(batch_size, flow_frames, flow_height, flow_width, 2)
    
    print(f"Input frames shape: {frames.shape}")
    print(f"Optical flows shape: {optical_flows.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(frames, optical_flows)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected: ({batch_size}, 2)")
    
    assert output.shape == (batch_size, 2), f"Expected output shape ({batch_size}, 2), got {output.shape}"
    
    # Test probabilities
    probs = torch.softmax(output, dim=1)
    print(f"\nProbabilities shape: {probs.shape}")
    print(f"Sample probabilities: {probs[0]}")
    print(f"Sum of probabilities: {probs[0].sum().item():.4f} (should be ~1.0)")
    
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size)), "Probabilities should sum to 1"
    
    print("\n✓ Model forward pass test passed!")
    
    # Test without optical flow
    print("\nTesting model without optical flow...")
    model_no_flow = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=False
    )
    
    with torch.no_grad():
        output_no_flow = model_no_flow(frames, None)
    
    print(f"Output shape (no flow): {output_no_flow.shape}")
    assert output_no_flow.shape == (batch_size, 2), "Model without flow should work"
    print("✓ Model without optical flow test passed!")
    
    return True


def test_model_parameters():
    """Test model parameter count."""
    print("\n" + "=" * 50)
    print("Model Parameters:")
    print("=" * 50)
    
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=True
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Expected to be in reasonable range (millions)
    assert total_params > 1_000_000, "Model should have at least 1M parameters"
    assert total_params < 100_000_000, "Model should have less than 100M parameters"
    
    print("✓ Parameter count test passed!")
    
    return True


if __name__ == '__main__':
    print("Running Model Tests")
    print("=" * 50)
    
    try:
        test_model_forward()
        test_model_parameters()
        print("\n" + "=" * 50)
        print("✓ All model tests passed!")
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
