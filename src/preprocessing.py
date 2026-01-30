"""
Video preprocessing module for deepfake detection.
Handles frame extraction, face detection, and normalization.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import os
from pathlib import Path


class VideoPreprocessor:
    """Preprocesses videos for deepfake detection."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224), 
                 max_frames: int = 30, face_cascade_path: Optional[str] = None):
        """
        Initialize video preprocessor.
        
        Args:
            target_size: Target size for face crops (height, width)
            max_frames: Maximum number of frames to extract
            face_cascade_path: Path to Haar cascade for face detection
        """
        self.target_size = target_size
        self.max_frames = max_frames
        
        # Load face detection cascade
        if face_cascade_path is None:
            # Try to use OpenCV's default cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
            else:
                raise FileNotFoundError("Face cascade not found. Please provide path.")
        else:
            self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
    
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """
        Extract frames from video.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of frames as numpy arrays
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calculate frame sampling interval
        if total_frames > self.max_frames:
            step = total_frames // self.max_frames
        else:
            step = 1
        
        frame_idx = 0
        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % step == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            
            frame_idx += 1
        
        cap.release()
        
        # Pad with last frame if needed
        while len(frames) < self.max_frames:
            if frames:
                frames.append(frames[-1].copy())
            else:
                # Create black frame if no frames extracted
                frames.append(np.zeros((480, 640, 3), dtype=np.uint8))
        
        return frames[:self.max_frames]
    
    def detect_face(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect face in frame.
        
        Args:
            frame: Input frame as RGB numpy array
            
        Returns:
            Bounding box (x, y, width, height) or None if no face detected
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(50, 50)
        )
        
        if len(faces) > 0:
            # Return largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            return tuple(largest_face)
        return None
    
    def crop_face(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crop and resize face from frame.
        
        Args:
            frame: Input frame
            bbox: Bounding box (x, y, width, height)
            
        Returns:
            Cropped and resized face
        """
        x, y, w, h = bbox
        
        # Add padding
        padding = 0.2
        x_pad = int(w * padding)
        y_pad = int(h * padding)
        
        x_start = max(0, x - x_pad)
        y_start = max(0, y - y_pad)
        x_end = min(frame.shape[1], x + w + x_pad)
        y_end = min(frame.shape[0], y + h + y_pad)
        
        face_crop = frame[y_start:y_end, x_start:x_end]
        
        # Resize to target size
        face_resized = cv2.resize(face_crop, self.target_size)
        
        return face_resized
    
    def preprocess_video(self, video_path: str) -> Tuple[np.ndarray, bool]:
        """
        Preprocess entire video: extract frames, detect faces, crop and normalize.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tuple of (processed_frames, success_flag)
            processed_frames: numpy array of shape (num_frames, height, width, channels)
        """
        frames = self.extract_frames(video_path)
        processed_frames = []
        faces_detected = 0
        
        for frame in frames:
            bbox = self.detect_face(frame)
            if bbox:
                face_crop = self.crop_face(frame, bbox)
                processed_frames.append(face_crop)
                faces_detected += 1
            else:
                # If no face detected, use center crop of frame
                h, w = frame.shape[:2]
                center_x, center_y = w // 2, h // 2
                crop_size = min(h, w) // 2
                x_start = max(0, center_x - crop_size // 2)
                y_start = max(0, center_y - crop_size // 2)
                x_end = min(w, x_start + crop_size)
                y_end = min(h, y_start + crop_size)
                
                face_crop = frame[y_start:y_end, x_start:x_end]
                face_crop = cv2.resize(face_crop, self.target_size)
                processed_frames.append(face_crop)
        
        if len(processed_frames) == 0:
            return None, False
        
        # Convert to numpy array and normalize
        processed_frames = np.array(processed_frames, dtype=np.float32)
        processed_frames = processed_frames / 255.0  # Normalize to [0, 1]
        
        success = faces_detected >= len(frames) * 0.5  # At least 50% frames should have faces
        
        return processed_frames, success
    
    def compute_optical_flow(self, frames: np.ndarray) -> np.ndarray:
        """
        Compute optical flow between consecutive frames to capture motion.
        
        Args:
            frames: Array of frames (num_frames, height, width, channels)
            
        Returns:
            Optical flow features (num_frames-1, height, width, 2)
        """
        flows = []
        gray_frames = []
        
        # Convert to grayscale
        for frame in frames:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                gray = (frame * 255).astype(np.uint8)
            gray_frames.append(gray)
        
        # Compute optical flow
        for i in range(len(gray_frames) - 1):
            flow = cv2.calcOpticalFlowFarneback(
                gray_frames[i], 
                gray_frames[i + 1],
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            flows.append(flow)
        
        flows = np.array(flows, dtype=np.float32)
        
        # Normalize flows
        flows = flows / (np.abs(flows).max() + 1e-8)
        
        return flows
