"""
Deepfake Detection System
"""

from .model import CNNLSTMDeepfakeDetector
from .preprocessing import VideoPreprocessor
from .dataset import DeepfakeDataset, collate_fn
from .inference import predict_video

# Import training functions only when needed (they require tensorboard)
try:
    from .train import train_epoch, validate
    __all__ = [
        'CNNLSTMDeepfakeDetector',
        'VideoPreprocessor',
        'DeepfakeDataset',
        'collate_fn',
        'train_epoch',
        'validate',
        'predict_video'
    ]
except ImportError:
    # If tensorboard not available, skip training imports
    __all__ = [
        'CNNLSTMDeepfakeDetector',
        'VideoPreprocessor',
        'DeepfakeDataset',
        'collate_fn',
        'predict_video'
    ]
