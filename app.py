#!/usr/bin/env python3
"""
Web interface for Deepfake Detection System
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import sys
from pathlib import Path
import json
from werkzeug.utils import secure_filename

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.inference import predict_video
from src.model import CNNLSTMDeepfakeDetector
from src.preprocessing import VideoPreprocessor
import torch
import torch.nn.functional as F

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['SECRET_KEY'] = 'deepfake-detection-secret-key'

# Allowed video extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('models', exist_ok=True)


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle video prediction."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    model_path = request.form.get('model_path', 'models/best_model.pth')
    use_demo = request.form.get('use_demo', 'false').lower() == 'true'
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: mp4, avi, mov, mkv, flv, wmv'}), 400
    
    # Check if model exists or use demo mode
    if not os.path.exists(model_path) and not use_demo:
        return jsonify({
            'error': f'Model not found at {model_path}. Enable demo mode or train a model first.',
            'demo_available': True
        }), 404
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Try to use actual model prediction first
        model_exists = os.path.exists(model_path)
        
        if model_exists:
            try:
                # Real prediction with model (even if not fully trained)
                result_data = predict_video(
                    model_path=model_path,
                    video_path=filepath,
                    use_optical_flow=True,
                    max_frames=30
                )
                
                result = {
                    'success': True,
                    'prediction': result_data['prediction'],
                    'confidence': round(result_data['confidence'], 4),
                    'probabilities': {
                        'real': round(result_data['probabilities']['real'], 4),
                        'fake': round(result_data['probabilities']['fake'], 4)
                    },
                    'preprocessing_success': result_data['preprocessing_success'],
                    'demo_mode': False,
                    'note': 'Using model prediction (may need training for better accuracy)'
                }
            except Exception as e:
                # If model prediction fails, fall back to demo
                print(f"Model prediction failed: {e}, using demo mode")
                use_demo = True
                model_exists = False
        
        # Demo mode - use actual preprocessing but simulated prediction
        if use_demo or not model_exists:
            import time
            import random
            
            # Actually preprocess the video
            try:
                preprocessor = VideoPreprocessor(target_size=(224, 224), max_frames=30)
                frames, success = preprocessor.preprocess_video(filepath)
                preprocessing_success = success if frames is not None else False
                
                # If preprocessing worked, use model if available for better demo
                if model_exists and frames is not None:
                    try:
                        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                        model = CNNLSTMDeepfakeDetector(
                            num_classes=2,
                            hidden_size=128,
                            num_layers=2,
                            dropout=0.3,
                            use_optical_flow=True
                        ).to(device)
                        
                        checkpoint = torch.load(model_path, map_location=device)
                        model.load_state_dict(checkpoint['model_state_dict'])
                        model.eval()
                        
                        # Convert frames to tensor
                        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
                        frames_tensor = frames_tensor.unsqueeze(0).to(device)
                        
                        # Compute optical flow
                        flows = preprocessor.compute_optical_flow(frames)
                        optical_flows = torch.from_numpy(flows).float()
                        optical_flows = optical_flows.unsqueeze(0).to(device)
                        
                        # Get prediction
                        with torch.no_grad():
                            outputs = model(frames_tensor, optical_flows)
                            probs = F.softmax(outputs, dim=1)
                            pred_class = torch.argmax(probs, dim=1).item()
                            confidence = probs[0, pred_class].item()
                        
                        prediction = 'Fake' if pred_class == 1 else 'Real'
                        real_prob = probs[0, 0].item()
                        fake_prob = probs[0, 1].item()
                        
                        result = {
                            'success': True,
                            'prediction': prediction,
                            'confidence': round(confidence, 4),
                            'probabilities': {
                                'real': round(real_prob, 4),
                                'fake': round(fake_prob, 4)
                            },
                            'preprocessing_success': preprocessing_success,
                            'demo_mode': True,
                            'note': 'Using model (untrained) - results may not be accurate. Train with data for better predictions.'
                        }
                    except Exception as e:
                        print(f"Model processing failed: {e}, using random demo")
                        # Fall back to random demo
                        fake_prob = round(random.uniform(0.3, 0.7), 4)
                        real_prob = round(1 - fake_prob, 4)
                        prediction = 'Fake' if fake_prob > 0.5 else 'Real'
                        confidence = max(fake_prob, real_prob)
                        
                        result = {
                            'success': True,
                            'prediction': prediction,
                            'confidence': confidence,
                            'probabilities': {
                                'real': real_prob,
                                'fake': fake_prob
                            },
                            'preprocessing_success': preprocessing_success,
                            'demo_mode': True,
                            'note': 'Demo mode - random predictions. Train model for accurate results.'
                        }
                else:
                    # Random demo if preprocessing failed
                    fake_prob = round(random.uniform(0.3, 0.7), 4)
                    real_prob = round(1 - fake_prob, 4)
                    prediction = 'Fake' if fake_prob > 0.5 else 'Real'
                    confidence = max(fake_prob, real_prob)
                    
                    result = {
                        'success': True,
                        'prediction': prediction,
                        'confidence': confidence,
                        'probabilities': {
                            'real': real_prob,
                            'fake': fake_prob
                        },
                        'preprocessing_success': preprocessing_success,
                        'demo_mode': True,
                        'note': 'Demo mode - random predictions. Train model for accurate results.'
                    }
            except Exception as e:
                # If preprocessing fails completely
                result = {
                    'success': False,
                    'error': f'Video processing failed: {str(e)}',
                    'demo_mode': True
                }
        
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify(result)
    
    except Exception as e:
        # Clean up on error
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.route('/models')
def list_models():
    """List available models."""
    models_dir = Path('models')
    models = []
    
    if models_dir.exists():
        for model_file in models_dir.glob('*.pth'):
            models.append({
                'name': model_file.name,
                'path': str(model_file),
                'size': model_file.stat().st_size
            })
    
    return jsonify({'models': models})


@app.route('/status')
def status():
    """Get system status."""
    has_model = os.path.exists('models/best_model.pth')
    
    return jsonify({
        'model_available': has_model,
        'model_path': 'models/best_model.pth' if has_model else None,
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'max_file_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024),
        'demo_mode_available': True
    })


if __name__ == '__main__':
    print("="*60)
    print("Deepfake Detection System - Web Interface")
    print("="*60)
    print("\nStarting server...")
    print("Open your browser and navigate to: http://localhost:8080")
    print("\nPress Ctrl+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=8080)
