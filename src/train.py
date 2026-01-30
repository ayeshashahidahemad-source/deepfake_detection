"""
Training script for deepfake detection model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from .model import CNNLSTMDeepfakeDetector
from .dataset import DeepfakeDataset, collate_fn
from .preprocessing import VideoPreprocessor


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (frames, labels, optical_flows, success) in enumerate(pbar):
        frames = frames.to(device)
        labels = labels.to(device)
        
        if optical_flows is not None:
            optical_flows = optical_flows.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(frames, optical_flows)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    return avg_loss, accuracy, precision, recall, f1


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='[Val]')
        for frames, labels, optical_flows, success in pbar:
            frames = frames.to(device)
            labels = labels.to(device)
            
            if optical_flows is not None:
                optical_flows = optical_flows.to(device)
            
            outputs = model(frames, optical_flows)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return avg_loss, accuracy, precision, recall, f1, cm


def main():
    parser = argparse.ArgumentParser(description='Train deepfake detection model')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing train/val splits')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--hidden_size', type=int, default=128,
                        help='LSTM hidden size')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--max_frames', type=int, default=30,
                        help='Maximum number of frames per video')
    parser.add_argument('--use_optical_flow', action='store_true',
                        help='Use optical flow features')
    parser.add_argument('--save_dir', type=str, default='./models',
                        help='Directory to save models')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory for tensorboard logs')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Setup data
    data_dir = Path(args.data_dir)
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'val'
    
    # Collect video paths and labels
    train_videos = []
    train_labels = []
    val_videos = []
    val_labels = []
    
    # Real videos (label 0)
    real_train_dir = train_dir / 'real'
    fake_train_dir = train_dir / 'fake'
    real_val_dir = val_dir / 'real'
    fake_val_dir = val_dir / 'fake'
    
    if real_train_dir.exists():
        train_videos.extend([str(p) for p in real_train_dir.glob('*.mp4')])
        train_videos.extend([str(p) for p in real_train_dir.glob('*.avi')])
        train_labels.extend([0] * len([p for p in real_train_dir.glob('*.mp4')] + 
                                      [p for p in real_train_dir.glob('*.avi')]))
    
    if fake_train_dir.exists():
        train_videos.extend([str(p) for p in fake_train_dir.glob('*.mp4')])
        train_videos.extend([str(p) for p in fake_train_dir.glob('*.avi')])
        train_labels.extend([1] * len([p for p in fake_train_dir.glob('*.mp4')] + 
                                      [p for p in fake_train_dir.glob('*.avi')]))
    
    if real_val_dir.exists():
        val_videos.extend([str(p) for p in real_val_dir.glob('*.mp4')])
        val_videos.extend([str(p) for p in real_val_dir.glob('*.avi')])
        val_labels.extend([0] * len([p for p in real_val_dir.glob('*.mp4')] + 
                                    [p for p in real_val_dir.glob('*.avi')]))
    
    if fake_val_dir.exists():
        val_videos.extend([str(p) for p in fake_val_dir.glob('*.mp4')])
        val_videos.extend([str(p) for p in fake_val_dir.glob('*.avi')])
        val_labels.extend([1] * len([p for p in fake_val_dir.glob('*.mp4')] + 
                                    [p for p in fake_val_dir.glob('*.avi')]))
    
    print(f'Found {len(train_videos)} training videos')
    print(f'Found {len(val_videos)} validation videos')
    
    if len(train_videos) == 0:
        raise ValueError("No training videos found!")
    
    # Setup preprocessor
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=args.max_frames
    )
    
    # Create datasets
    train_dataset = DeepfakeDataset(
        train_videos, train_labels, preprocessor,
        use_optical_flow=args.use_optical_flow
    )
    val_dataset = DeepfakeDataset(
        val_videos, val_labels, preprocessor,
        use_optical_flow=args.use_optical_flow
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate_fn
    )
    
    # Create model
    model = CNNLSTMDeepfakeDetector(
        num_classes=2,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_optical_flow=args.use_optical_flow
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Tensorboard writer
    writer = SummaryWriter(args.log_dir)
    
    # Training loop
    best_val_f1 = 0.0
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_acc, train_prec, train_rec, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc, val_prec, val_rec, val_f1, val_cm = validate(
            model, val_loader, criterion, device
        )
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('F1/Train', train_f1, epoch)
        writer.add_scalar('F1/Val', val_f1, epoch)
        
        print(f'\nEpoch {epoch}/{args.epochs}:')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}')
        print(f'  Confusion Matrix:\n{val_cm}')
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'args': args
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f'  Saved best model (F1: {val_f1:.4f})')
    
    writer.close()
    print('Training completed!')


if __name__ == '__main__':
    main()
