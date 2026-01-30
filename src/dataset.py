"""
Dataset class for loading video data for deepfake detection.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from .preprocessing import VideoPreprocessor


class DeepfakeDataset(Dataset):
    """Dataset for deepfake detection videos."""
    
    def __init__(self, video_paths: List[str], labels: List[int], 
                 preprocessor: VideoPreprocessor, use_optical_flow: bool = True,
                 transform=None):
        """
        Initialize dataset.
        
        Args:
            video_paths: List of paths to video files
            labels: List of labels (0=real, 1=fake)
            preprocessor: VideoPreprocessor instance
            use_optical_flow: Whether to compute optical flow
            transform: Optional data augmentation transform
        """
        self.video_paths = video_paths
        self.labels = labels
        self.preprocessor = preprocessor
        self.use_optical_flow = use_optical_flow
        self.transform = transform
        
        assert len(video_paths) == len(labels), "Paths and labels must have same length"
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (frames, label, optical_flows, success_flag)
        """
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        # Preprocess video
        frames, success = self.preprocessor.preprocess_video(video_path)
        
        if frames is None:
            # Create dummy data if preprocessing failed
            frames = np.zeros((self.preprocessor.max_frames, 
                             *self.preprocessor.target_size, 3), 
                            dtype=np.float32)
            success = False
        
        # Apply transform if provided
        if self.transform:
            frames = self.transform(frames)
        
        # Convert to tensor and change format: (T, H, W, C) -> (T, C, H, W)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        
        # Compute optical flow if needed
        optical_flows = None
        if self.use_optical_flow:
            # Convert back to numpy for optical flow computation
            frames_np = frames.permute(0, 2, 3, 1).numpy()
            flows = self.preprocessor.compute_optical_flow(frames_np)
            optical_flows = torch.from_numpy(flows).float()
            # Change format: (T, H, W, 2) -> (T, 2, H, W) if needed, but keep as (T, H, W, 2) for now
            # The model will handle the reshaping
        
        label = torch.tensor(label, dtype=torch.long)
        
        return frames, label, optical_flows, success


def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Custom collate function to handle variable-length sequences.
    
    Args:
        batch: List of samples
        
    Returns:
        Batched tensors
    """
    frames_list, labels_list, flows_list, success_list = zip(*batch)
    
    # Stack frames (assuming all have same number of frames)
    frames = torch.stack(frames_list, dim=0)
    labels = torch.stack(labels_list, dim=0)
    success = torch.tensor(success_list, dtype=torch.bool)
    
    # Stack optical flows if present
    if flows_list[0] is not None:
        flows = torch.stack(flows_list, dim=0)
    else:
        flows = None
    
    return frames, labels, flows, success
