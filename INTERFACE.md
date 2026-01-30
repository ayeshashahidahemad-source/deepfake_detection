# Web Interface Guide

## 🚀 Quick Start

The web interface is now running! 

### Access the Interface

Open your web browser and navigate to:

**http://localhost:8080**

**Note**: Port 5000 is often used by Apple AirPlay on macOS, so we use port 8080 instead.

### Features

1. **Upload Videos**: Drag & drop or click to upload video files
2. **Select Model**: Choose from available trained models
3. **Analyze**: Get real-time deepfake detection results
4. **View Results**: See confidence scores and probabilities

### Supported Formats

- MP4
- AVI
- MOV
- MKV
- FLV
- WMV

**Maximum file size**: 500MB

## 🎯 How to Use

1. **Start the Server** (if not already running):
   ```bash
   cd deepfake_detection
   venv/bin/python app.py
   ```

2. **Open Browser**: Navigate to http://localhost:8080

3. **Upload Video**: 
   - Click the upload area or drag & drop a video file
   - Select a model (if you have multiple)
   - Click "Analyze Video"

4. **View Results**:
   - Prediction (Real/Fake)
   - Confidence score
   - Probability breakdown
   - Preprocessing status

## 🛠️ Troubleshooting

### Server Not Starting

```bash
# Make sure you're in the project directory
cd deepfake_detection

# Activate virtual environment
source venv/bin/activate  # or use venv/bin/python directly

# Install Flask if needed
pip install flask

# Start server
python app.py
```

### Port Already in Use

The default port is 8080 (port 5000 is often used by Apple AirPlay on macOS). 
If port 8080 is busy, edit `app.py` and change:
```python
app.run(debug=True, host='0.0.0.0', port=8080)
```
to a different port (e.g., `port=5001` or `port=3000`)

### No Model Available

The interface will show a warning if no model is found. You need to:
1. Train a model first: `python scripts/train_model.py --data_dir ./data`
2. Or place a trained model at `models/best_model.pth`

## 📱 Interface Features

- **Modern UI**: Clean, gradient-based design
- **Drag & Drop**: Easy file upload
- **Real-time Feedback**: Loading indicators and progress
- **Detailed Results**: Comprehensive analysis output
- **Error Handling**: Clear error messages

## 🔒 Security Notes

- The interface runs on localhost by default
- Uploaded files are automatically deleted after processing
- Maximum file size is limited to 500MB
- Only video files are accepted

## 🌐 Network Access

To access from other devices on your network:

1. Find your local IP address:
   ```bash
   # macOS/Linux
   ifconfig | grep "inet "
   ```

2. Access from another device:
   ```
   http://YOUR_IP_ADDRESS:8080
   ```

**Note**: Make sure your firewall allows connections on port 8080.

## 🛑 Stopping the Server

Press `Ctrl+C` in the terminal where the server is running, or:

```bash
# Find and kill the process
lsof -ti:8080 | xargs kill
```

## 💡 Tips

- Keep the terminal window open while using the interface
- Check the terminal for detailed error messages
- Large videos may take longer to process
- Ensure you have a trained model before analyzing videos
