# High Accuracy Training Guide (99%+ Target)

This guide explains how to achieve 99%+ accuracy with the advanced deepfake detection model.

## 🎯 Advanced Model Features

The advanced model includes:

1. **Enhanced Architecture**
   - ResNet50 backbone (instead of ResNet18) for richer features
   - 3-layer bidirectional LSTM (256 hidden units)
   - Self-attention mechanism for temporal modeling
   - Multi-scale feature extraction

2. **Advanced Training Techniques**
   - Focal Loss for handling class imbalance
   - Mixup data augmentation
   - Gradient clipping for stability
   - Cosine annealing with warm restarts
   - Early stopping to prevent overfitting
   - Weight decay regularization

3. **Better Metrics**
   - ROC-AUC score tracking
   - Comprehensive validation metrics
   - Confusion matrix analysis

## 🚀 Training for 99%+ Accuracy

### Step 1: Prepare High-Quality Dataset

**Requirements:**
- **Minimum 500-1000 videos per class** (real and fake)
- **Balanced dataset** (equal number of real/fake)
- **High-quality videos** (minimum 480p, preferably 720p+)
- **Diverse sources** (different people, lighting, backgrounds)
- **Proper train/val split** (80/20 or 70/30)

**Dataset Structure:**
```
data/
├── train/
│   ├── real/    # 400-800 real videos
│   └── fake/    # 400-800 fake videos
└── val/
    ├── real/    # 100-200 real videos
    └── fake/    # 100-200 fake videos
```

### Step 2: Train with Advanced Configuration

```bash
cd deepfake_detection
venv/bin/python scripts/train_advanced.py \
    --data_dir ./data \
    --epochs 100 \
    --batch_size 4 \
    --lr 0.0001 \
    --hidden_size 256 \
    --num_layers 3 \
    --dropout 0.4 \
    --max_frames 30 \
    --use_optical_flow \
    --use_attention \
    --use_focal_loss \
    --use_mixup \
    --patience 15 \
    --save_dir ./models \
    --log_dir ./logs
```

### Step 3: Monitor Training

```bash
tensorboard --logdir ./logs
```

**Key Metrics to Watch:**
- **Validation Accuracy**: Should reach 0.99+ (99%+)
- **Validation F1**: Should be > 0.98
- **ROC-AUC**: Should be > 0.99
- **Loss**: Should decrease steadily without overfitting

### Step 4: Fine-Tuning for Maximum Accuracy

If you don't reach 99% after initial training:

1. **Increase Training Data**
   - Add more diverse videos
   - Ensure high quality
   - Balance classes perfectly

2. **Adjust Hyperparameters**
   ```bash
   # Try different learning rates
   --lr 0.00005  # Lower learning rate
   
   # Adjust dropout
   --dropout 0.3  # Less dropout if underfitting
   --dropout 0.5  # More dropout if overfitting
   
   # Increase model capacity
   --hidden_size 512  # Larger hidden size
   --num_layers 4     # More LSTM layers
   ```

3. **Use Ensemble Methods**
   - Train multiple models with different seeds
   - Average predictions for final result

4. **Data Augmentation**
   - Already included: Mixup
   - Consider adding: rotation, brightness, contrast adjustments

## 📊 Expected Results

With proper dataset and training:

- **Training Accuracy**: 99.5%+
- **Validation Accuracy**: 99.0%+
- **F1 Score**: 0.99+
- **ROC-AUC**: 0.99+

## 🔧 Advanced Configuration Options

### All Available Flags

```bash
--data_dir          # Path to data directory
--epochs            # Number of epochs (default: 100)
--batch_size        # Batch size (default: 4, adjust based on GPU)
--lr                # Learning rate (default: 0.0001)
--hidden_size       # LSTM hidden size (default: 256)
--num_layers        # LSTM layers (default: 3)
--dropout           # Dropout rate (default: 0.4)
--max_frames        # Frames per video (default: 30)
--use_optical_flow  # Enable optical flow
--use_attention     # Enable attention (default: True)
--use_focal_loss    # Use focal loss instead of CE
--use_mixup         # Enable mixup augmentation
--patience          # Early stopping patience (default: 15)
--save_dir          # Model save directory
--log_dir           # TensorBoard log directory
```

## 💡 Tips for Maximum Accuracy

1. **Data Quality > Quantity**
   - 500 high-quality videos > 2000 low-quality videos
   - Ensure clear faces in all videos
   - Good lighting and resolution

2. **Proper Validation**
   - Use separate validation set (never seen during training)
   - Test on completely unseen data
   - Cross-validation if possible

3. **Avoid Overfitting**
   - Use early stopping
   - Monitor train/val gap
   - Increase dropout if gap is large

4. **Learning Rate**
   - Start with 0.0001
   - Reduce if loss plateaus
   - Use scheduler (already included)

5. **Batch Size**
   - Smaller batches (4-8) often work better
   - Adjust based on GPU memory
   - Use gradient accumulation if needed

## 🎓 Model Comparison

| Feature | Standard Model | Advanced Model |
|---------|---------------|----------------|
| Backbone | ResNet18 | ResNet50 |
| LSTM Layers | 2 | 3 |
| Hidden Size | 128 | 256 |
| Attention | No | Yes |
| Focal Loss | No | Optional |
| Mixup | No | Optional |
| Parameters | ~12M | ~50M+ |
| Target Accuracy | 85-95% | 99%+ |

## ⚠️ Important Notes

1. **Training Time**: Advanced model takes 3-5x longer to train
2. **GPU Memory**: Requires more GPU memory (8GB+ recommended)
3. **Dataset Size**: Needs larger, higher-quality dataset
4. **Patience**: May need 50-100 epochs to reach 99%

## 📈 Monitoring Progress

Watch for these signs of good training:

✅ Validation accuracy steadily increasing
✅ Train/val gap staying small (< 2%)
✅ Loss decreasing smoothly
✅ F1 score improving
✅ ROC-AUC > 0.99

## 🚨 Troubleshooting

**Accuracy stuck below 95%:**
- Check dataset quality and balance
- Increase model capacity
- Try different learning rates
- Add more training data

**Overfitting (train >> val):**
- Increase dropout
- Add more regularization
- Reduce model capacity
- Get more training data

**Underfitting (both low):**
- Increase model capacity
- Reduce dropout
- Train for more epochs
- Check data preprocessing

## 🎯 Success Criteria

You've achieved 99%+ accuracy when:
- ✅ Validation accuracy ≥ 0.99
- ✅ F1 score ≥ 0.99
- ✅ ROC-AUC ≥ 0.99
- ✅ Confusion matrix shows < 1% errors
- ✅ Generalizes to unseen test data

Good luck achieving 99%+ accuracy! 🚀
