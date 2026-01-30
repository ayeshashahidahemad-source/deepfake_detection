"""
CNN-LSTM model for deepfake detection.
Analyzes both facial appearance and motion patterns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class CNNLSTMDeepfakeDetector(nn.Module):
    """
    CNN-LSTM model for deepfake detection.
    Uses CNN for spatial features (appearance) and LSTM for temporal features (motion).
    """
    
    def __init__(self, num_classes: int = 2, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.3, 
                 use_optical_flow: bool = True):
        """
        Initialize CNN-LSTM model.
        
        Args:
            num_classes: Number of output classes (2 for real/fake)
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            use_optical_flow: Whether to use optical flow features
        """
        super(CNNLSTMDeepfakeDetector, self).__init__()
        
        self.use_optical_flow = use_optical_flow
        
        # CNN backbone for appearance features (using ResNet18)
        resnet = models.resnet18(pretrained=True)
        # Remove the final fully connected layer
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # CNN for optical flow (if used)
        if use_optical_flow:
            self.flow_cnn = nn.Sequential(
                nn.Conv2d(2, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            flow_feature_size = 128
        else:
            flow_feature_size = 0
        
        # ResNet18 outputs 512 features
        cnn_feature_size = 512
        
        # Feature fusion
        if use_optical_flow:
            combined_feature_size = cnn_feature_size + flow_feature_size
        else:
            combined_feature_size = cnn_feature_size
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=combined_feature_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Final classification layers
        lstm_output_size = hidden_size * 2  # Bidirectional
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, frames: torch.Tensor, optical_flows: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            frames: Input frames (batch_size, num_frames, channels, height, width)
            optical_flows: Optical flow features (batch_size, num_frames-1, height, width, 2)
            
        Returns:
            Classification logits (batch_size, num_classes)
        """
        batch_size, num_frames, channels, height, width = frames.shape
        
        # Process each frame through CNN
        frames_flat = frames.view(batch_size * num_frames, channels, height, width)
        cnn_features = self.cnn_backbone(frames_flat)  # (batch*frames, 512, 1, 1)
        cnn_features = cnn_features.view(batch_size, num_frames, -1)  # (batch, frames, 512)
        
        # Process optical flow if provided
        if self.use_optical_flow and optical_flows is not None:
            flow_batch, flow_frames, flow_h, flow_w, flow_channels = optical_flows.shape
            
            # Reshape for CNN: (batch, frames, h, w, channels) -> (batch*frames, channels, h, w)
            flows_flat = optical_flows.view(flow_batch * flow_frames, flow_channels, flow_h, flow_w)
            flow_features = self.flow_cnn(flows_flat)  # (batch*frames, 128, 1, 1)
            flow_features = flow_features.view(flow_batch, flow_frames, -1)  # (batch, frames, 128)
            
            # Align frame count (optical flow has one less frame)
            if flow_frames == num_frames - 1:
                # Pad flow features to match frame count
                # Use last flow feature for the last frame
                last_flow = flow_features[:, -1:, :]
                flow_features = torch.cat([flow_features, last_flow], dim=1)
            
            # Concatenate appearance and motion features
            combined_features = torch.cat([cnn_features, flow_features], dim=2)
        else:
            combined_features = cnn_features
        
        # Process through LSTM
        lstm_out, (hidden, cell) = self.lstm(combined_features)
        
        # Use the last hidden state for classification
        # For bidirectional LSTM, concatenate forward and backward hidden states
        if self.lstm.bidirectional:
            forward_hidden = hidden[-2]  # Last forward layer
            backward_hidden = hidden[-1]  # Last backward layer
            final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            final_hidden = hidden[-1]
        
        # Classification
        output = self.classifier(final_hidden)
        
        return output
    
    def predict_proba(self, frames: torch.Tensor, optical_flows: torch.Tensor = None) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            frames: Input frames
            optical_flows: Optical flow features
            
        Returns:
            Probability distribution (batch_size, num_classes)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(frames, optical_flows)
            probs = F.softmax(logits, dim=1)
        return probs
