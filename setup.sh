#!/bin/bash
# Setup script for deepfake detection system

echo "Setting up Deepfake Detection System..."
echo "========================================"

# Create necessary directories
echo "Creating directories..."
mkdir -p data/train/real
mkdir -p data/train/fake
mkdir -p data/val/real
mkdir -p data/val/fake
mkdir -p models
mkdir -p logs

echo "Directories created!"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

echo "Python version: $(python3 --version)"

# Install dependencies
echo ""
echo "Installing Python dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo ""
    echo "Setup completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Organize your video data in data/train/ and data/val/ directories"
    echo "2. Train the model: python scripts/train_model.py --data_dir ./data"
    echo "3. Predict videos: python scripts/predict.py --model_path ./models/best_model.pth --video_path <video>"
else
    echo ""
    echo "Error: Failed to install dependencies"
    echo "You may need to install system dependencies first:"
    echo "  macOS: brew install cmake"
    echo "  Ubuntu: sudo apt-get install cmake libopenblas-dev liblapack-dev"
    exit 1
fi
