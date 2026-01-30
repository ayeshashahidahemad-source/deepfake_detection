#!/usr/bin/env python3
"""
Create a minimal pre-trained model for demo purposes.
This creates a model with reasonable weights even without training data.
"""

import sys
import torch
import torch.nn as nn
from pathlib import Path
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import CNNLSTMDeepfakeDetector

def create_minimal_model():
    """Create a minimal model with initialized weights."""
    print("Creating minimal model for demo...")
    
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_optical_flow=True
    )
    
    # Initialize classifier with better weights
    for module in model.classifier:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/best_model.pth'
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': 0,
        'val_f1': 0.5,
        'note': 'Minimal initialized model - not trained. For demo purposes only.'
    }, model_path)
    
    print(f"✓ Minimal model saved to {model_path}")
    print("⚠ Note: This is an untrained model. For real predictions, train with actual data.")
    
    return model_path

if __name__ == '__main__':
    create_minimal_model()
