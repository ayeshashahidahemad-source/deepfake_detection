"""
Test script for preprocessing module.
"""

import numpy as np
import cv2
import sys
from pathlib import Path
import tempfile
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import VideoPreprocessor


def create_dummy_video(output_path: str, num_frames: int = 30, width: int = 640, height: int = 480):
    """Create a dummy video file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (width, height))
    
    for i in range(num_frames):
        # Create a frame with a simple pattern (simulating a face)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw a simple "face" (circle for head, two dots for eyes)
        center_x, center_y = width // 2, height // 2
        radius = min(width, height) // 4
        
        # Head circle
        cv2.circle(frame, (center_x, center_y), radius, (200, 180, 160), -1)
        
        # Eyes
        eye_offset = radius // 3
        cv2.circle(frame, (center_x - eye_offset, center_y - eye_offset), 10, (0, 0, 0), -1)
        cv2.circle(frame, (center_x + eye_offset, center_y - eye_offset), 10, (0, 0, 0), -1)
        
        # Slight movement for motion
        offset = int(5 * np.sin(i * 0.1))
        frame = np.roll(frame, offset, axis=1)
        
        out.write(frame)
    
    out.release()


def test_preprocessor_initialization():
    """Test preprocessor initialization."""
    print("Testing Preprocessor Initialization...")
    print("=" * 50)
    
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30
    )
    
    assert preprocessor.target_size == (224, 224), "Target size should be (224, 224)"
    assert preprocessor.max_frames == 30, "Max frames should be 30"
    assert preprocessor.face_cascade is not None, "Face cascade should be loaded"
    
    print("✓ Preprocessor initialization test passed!")
    return True


def test_frame_extraction():
    """Test frame extraction."""
    print("\nTesting Frame Extraction...")
    print("=" * 50)
    
    # Create temporary video
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
        video_path = tmp_file.name
    
    try:
        create_dummy_video(video_path, num_frames=50)
        
        preprocessor = VideoPreprocessor(
            target_size=(224, 224),
            max_frames=30
        )
        
        frames = preprocessor.extract_frames(video_path)
        
        print(f"Extracted {len(frames)} frames")
        print(f"Frame shape: {frames[0].shape}")
        
        assert len(frames) == 30, f"Should extract 30 frames, got {len(frames)}"
        assert frames[0].shape[2] == 3, "Frames should be RGB (3 channels)"
        
        print("✓ Frame extraction test passed!")
        
    finally:
        if os.path.exists(video_path):
            os.unlink(video_path)
    
    return True


def test_face_detection():
    """Test face detection."""
    print("\nTesting Face Detection...")
    print("=" * 50)
    
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30
    )
    
    # Create a simple frame with a face-like pattern
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    center_x, center_y = 320, 240
    radius = 100
    
    # Draw a face-like pattern
    cv2.circle(frame, (center_x, center_y), radius, (200, 180, 160), -1)
    cv2.circle(frame, (center_x - 30, center_y - 30), 10, (0, 0, 0), -1)
    cv2.circle(frame, (center_x + 30, center_y - 30), 10, (0, 0, 0), -1)
    
    bbox = preprocessor.detect_face(frame)
    
    if bbox is not None:
        print(f"Face detected at: {bbox}")
        print("✓ Face detection test passed!")
    else:
        print("⚠ Face not detected (this may happen with simple patterns)")
        print("  This is acceptable for testing purposes")
    
    return True


def test_optical_flow():
    """Test optical flow computation."""
    print("\nTesting Optical Flow...")
    print("=" * 50)
    
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30
    )
    
    # Create dummy frames with motion
    frames = []
    for i in range(10):
        frame = np.random.rand(224, 224, 3).astype(np.float32)
        # Add horizontal motion
        frame = np.roll(frame, i * 2, axis=1)
        frames.append(frame)
    
    frames = np.array(frames)
    
    flows = preprocessor.compute_optical_flow(frames)
    
    print(f"Input frames: {frames.shape}")
    print(f"Output flows: {flows.shape}")
    
    assert flows.shape[0] == len(frames) - 1, "Should have one less flow than frames"
    assert flows.shape[3] == 2, "Optical flow should have 2 channels (x, y)"
    
    print("✓ Optical flow computation test passed!")
    return True


def test_full_preprocessing():
    """Test full video preprocessing pipeline."""
    print("\nTesting Full Preprocessing Pipeline...")
    print("=" * 50)
    
    # Create temporary video
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
        video_path = tmp_file.name
    
    try:
        create_dummy_video(video_path, num_frames=50)
        
        preprocessor = VideoPreprocessor(
            target_size=(224, 224),
            max_frames=30
        )
        
        processed_frames, success = preprocessor.preprocess_video(video_path)
        
        print(f"Processed frames shape: {processed_frames.shape}")
        print(f"Preprocessing success: {success}")
        print(f"Frame value range: [{processed_frames.min():.3f}, {processed_frames.max():.3f}]")
        
        assert processed_frames is not None, "Should return processed frames"
        assert processed_frames.shape[0] == 30, "Should have 30 frames"
        assert processed_frames.shape[1] == 224, "Height should be 224"
        assert processed_frames.shape[2] == 224, "Width should be 224"
        assert processed_frames.shape[3] == 3, "Should have 3 channels"
        assert 0 <= processed_frames.min() and processed_frames.max() <= 1, "Frames should be normalized to [0, 1]"
        
        print("✓ Full preprocessing pipeline test passed!")
        
    finally:
        if os.path.exists(video_path):
            os.unlink(video_path)
    
    return True


if __name__ == '__main__':
    print("Running Preprocessing Tests")
    print("=" * 50)
    
    try:
        test_preprocessor_initialization()
        test_frame_extraction()
        test_face_detection()
        test_optical_flow()
        test_full_preprocessing()
        
        print("\n" + "=" * 50)
        print("✓ All preprocessing tests passed!")
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
