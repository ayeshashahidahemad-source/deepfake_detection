"""
Advanced CNN-LSTM model for high-accuracy deepfake detection (target: 99%+).
Uses ensemble techniques, attention mechanisms, and advanced architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


class AttentionLayer(nn.Module):
    """Self-attention mechanism for temporal features."""
    
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.scale = math.sqrt(hidden_size)
        
    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        return attn_output, attn_weights


class AdvancedCNNLSTMDeepfakeDetector(nn.Module):
    """
    Advanced CNN-LSTM model with attention and ensemble techniques.
    Designed for 99%+ accuracy.
    """
    
    def __init__(self, num_classes: int = 2, hidden_size: int = 256, 
                 num_layers: int = 3, dropout: float = 0.4, 
                 use_optical_flow: bool = True, use_attention: bool = True):
        """
        Initialize advanced model.
        
        Args:
            num_classes: Number of output classes (2 for real/fake)
            hidden_size: LSTM hidden size (increased for better capacity)
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            use_optical_flow: Whether to use optical flow features
            use_attention: Whether to use attention mechanism
        """
        super(AdvancedCNNLSTMDeepfakeDetector, self).__init__()
        
        self.use_optical_flow = use_optical_flow
        self.use_attention = use_attention
        
        # Enhanced CNN backbone - Use ResNet50 for better features
        resnet = models.resnet50(pretrained=True)
        # Remove the final fully connected layer
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # Additional CNN layers for fine-tuning
        self.cnn_refinement = nn.Sequential(
            nn.Conv2d(2048, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Enhanced CNN for optical flow
        if use_optical_flow:
            self.flow_cnn = nn.Sequential(
                nn.Conv2d(2, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            flow_feature_size = 512
        else:
            flow_feature_size = 0
        
        # ResNet50 outputs 2048 features, refined to 1024
        cnn_feature_size = 1024
        
        # Feature fusion with projection
        if use_optical_flow:
            combined_feature_size = cnn_feature_size + flow_feature_size
            # Projection layer for better feature fusion
            self.feature_projection = nn.Sequential(
                nn.Linear(combined_feature_size, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5),
                nn.Linear(1024, 512)
            )
            lstm_input_size = 512
        else:
            self.feature_projection = nn.Sequential(
                nn.Linear(cnn_feature_size, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5)
            )
            lstm_input_size = 512
        
        # Enhanced LSTM with more layers and bidirectional
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        if use_attention:
            self.attention = AttentionLayer(hidden_size * 2)  # Bidirectional
            self.attention_norm = nn.LayerNorm(hidden_size * 2)
        
        # Multi-scale feature extraction
        self.temporal_pooling = nn.AdaptiveAvgPool1d(1)
        
        # Enhanced classification layers with residual connections
        lstm_output_size = hidden_size * 2  # Bidirectional
        
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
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
        
        # Process each frame through enhanced CNN
        frames_flat = frames.view(batch_size * num_frames, channels, height, width)
        cnn_features = self.cnn_backbone(frames_flat)  # (batch*frames, 2048, 1, 1)
        cnn_features = self.cnn_refinement(cnn_features)  # (batch*frames, 1024, 1, 1)
        cnn_features = cnn_features.view(batch_size, num_frames, -1)  # (batch, frames, 1024)
        
        # Process optical flow if provided
        if self.use_optical_flow and optical_flows is not None:
            flow_batch, flow_frames, flow_h, flow_w, flow_channels = optical_flows.shape
            
            # Reshape for CNN
            flows_flat = optical_flows.view(flow_batch * flow_frames, flow_channels, flow_h, flow_w)
            flow_features = self.flow_cnn(flows_flat)  # (batch*frames, 512, 1, 1)
            flow_features = flow_features.view(flow_batch, flow_frames, -1)  # (batch, frames, 512)
            
            # Align frame count
            if flow_frames == num_frames - 1:
                last_flow = flow_features[:, -1:, :]
                flow_features = torch.cat([flow_features, last_flow], dim=1)
            
            # Concatenate appearance and motion features
            combined_features = torch.cat([cnn_features, flow_features], dim=2)
        else:
            combined_features = cnn_features
        
        # Project features
        combined_features = self.feature_projection(combined_features)
        
        # Process through enhanced LSTM
        lstm_out, (hidden, cell) = self.lstm(combined_features)
        
        # Apply attention if enabled
        if self.use_attention:
            attn_out, attn_weights = self.attention(lstm_out)
            attn_out = self.attention_norm(attn_out + lstm_out)  # Residual connection
            # Use attention-weighted average
            final_features = attn_out.mean(dim=1)
        else:
            # Use last hidden state
            if self.lstm.bidirectional:
                forward_hidden = hidden[-2]
                backward_hidden = hidden[-1]
                final_features = torch.cat([forward_hidden, backward_hidden], dim=1)
            else:
                final_features = hidden[-1]
        
        # Classification
        output = self.classifier(final_features)
        
        return output
    
    def predict_proba(self, frames: torch.Tensor, optical_flows: torch.Tensor = None) -> torch.Tensor:
        """Get probability predictions."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(frames, optical_flows)
            probs = F.softmax(logits, dim=1)
        return probs
