#!/usr/bin/env python3
"""
Deep Autoencoder for Zero-Day DDoS Detection
WAF-style Binary Anomaly Detection System
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")

class DeepAutoencoder(nn.Module):
    """
    Deep Autoencoder for DDoS Anomaly Detection
    Architecture: 25 -> 16 -> 8 -> 16 -> 25
    """
    def __init__(self, input_dim=25):
        super(DeepAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, input_dim),
            nn.Sigmoid()  # Output between 0-1
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class DDoSDetector:
    """
    Zero-Day DDoS Detection System using Deep Autoencoder
    """
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = None
        self.device = device
        
    def load_and_preprocess_data(self, csv_path):
        """Load and preprocess the DDoS dataset"""
        print("📊 Loading dataset...")
        df = pd.read_csv(csv_path)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Labels: {df['Label'].value_counts().to_dict()}")
        
        # Separate features and labels
        features = df.drop('Label', axis=1)
        labels = df['Label']
        
        # Extract normal traffic for training (unsupervised)
        normal_mask = labels == 'Normal'
        normal_features = features[normal_mask]
        
        print(f"🔵 Normal samples for training: {len(normal_features)}")
        
        # Normalize features
        normal_features_scaled = self.scaler.fit_transform(normal_features)
        
        # Split normal data for training and validation
        train_normal, val_normal = train_test_split(
            normal_features_scaled, test_size=0.2, random_state=42
        )
        
        print(f"📈 Training samples: {len(train_normal)}")
        print(f"📊 Validation samples: {len(val_normal)}")
        
        # Prepare test data (all labels including zero-day HTTP Flooding)
        all_features_scaled = self.scaler.transform(features)
        test_labels_binary = (labels != 'Normal').astype(int)  # Binary: 0=Normal, 1=Attack
        
        return (train_normal, val_normal, all_features_scaled, 
                test_labels_binary.values, labels.values)
    
    def create_model(self, input_dim):
        """Create the autoencoder model"""
        self.model = DeepAutoencoder(input_dim).to(self.device)
        print("🏗️ Model created:")
        print(self.model)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"📊 Total parameters: {total_params:,}")
        
    def train_model(self, train_data, val_data, epochs=100, batch_size=512):
        """Train the autoencoder on normal data only"""
        print("\n🚀 Starting training...")
        
        # Create data loaders
        train_tensor = torch.FloatTensor(train_data).to(self.device)
        val_tensor = torch.FloatTensor(val_data).to(self.device)
        
        train_dataset = TensorDataset(train_tensor, train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        train_losses = []
        val_losses = []
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in tqdm(range(epochs), desc="Training"):
            # Training
            self.model.train()
            train_loss = 0
            for batch_data, _ in train_loader:
                optimizer.zero_grad()
                reconstructed = self.model(batch_data)
                loss = criterion(reconstructed, batch_data)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_reconstructed = self.model(val_tensor)
                val_loss = criterion(val_reconstructed, val_tensor).item()
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_autoencoder.pth')
            else:
                patience_counter += 1
                if patience_counter >= 15:
                    print(f"\n⏹️ Early stopping at epoch {epoch}")
                    break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('best_autoencoder.pth'))
        print("✅ Training completed!")
        
        return train_losses, val_losses
    
    def find_threshold(self, val_data):
        """Find optimal threshold using validation data"""
        print("\n🎯 Finding optimal threshold...")
        
        self.model.eval()
        with torch.no_grad():
            val_tensor = torch.FloatTensor(val_data).to(self.device)
            reconstructed = self.model(val_tensor)
            mse = torch.mean((val_tensor - reconstructed) ** 2, dim=1)
            reconstruction_errors = mse.cpu().numpy()
        
        # Use 95th percentile as threshold (allowing 5% false positives on normal data)
        self.threshold = np.percentile(reconstruction_errors, 95)
        print(f"📊 Optimal threshold: {self.threshold:.6f}")
        
        return reconstruction_errors
    
    def evaluate_model(self, test_features, test_labels, original_labels):
        """Evaluate model on test data including zero-day detection"""
        print("\n📈 Evaluating model...")
        
        self.model.eval()
        with torch.no_grad():
            test_tensor = torch.FloatTensor(test_features).to(self.device)
            reconstructed = self.model(test_tensor)
            mse = torch.mean((test_tensor - reconstructed) ** 2, dim=1)
            reconstruction_errors = mse.cpu().numpy()
        
        # Binary predictions based on threshold
        predictions = (reconstruction_errors > self.threshold).astype(int)
        
        # Overall performance
        print("🔍 OVERALL PERFORMANCE:")
        print(classification_report(test_labels, predictions, 
                                  target_names=['Normal', 'Attack']))
        
        # Zero-day HTTP Flooding performance
        http_flood_mask = original_labels == 'HTTP Flooding'
        if np.sum(http_flood_mask) > 0:
            http_flood_predictions = predictions[http_flood_mask]
            http_flood_labels = test_labels[http_flood_mask]
            
            print("\n🎯 ZERO-DAY HTTP FLOODING DETECTION:")
            print(f"HTTP Flood samples: {len(http_flood_labels)}")
            print(f"Correctly detected: {np.sum(http_flood_predictions)}")
            print(f"Detection rate: {np.mean(http_flood_predictions)*100:.2f}%")
        
        # ROC-AUC
        auc_score = roc_auc_score(test_labels, reconstruction_errors)
        print(f"\n📊 ROC-AUC Score: {auc_score:.4f}")
        
        return reconstruction_errors, predictions
    
    def plot_results(self, train_losses, val_losses, reconstruction_errors, test_labels):
        """Plot training progress and results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training losses
        axes[0,0].plot(train_losses, label='Train Loss', color='blue')
        axes[0,0].plot(val_losses, label='Validation Loss', color='orange')
        axes[0,0].set_title('Training Progress')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('MSE Loss')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Reconstruction error distribution
        normal_errors = reconstruction_errors[test_labels == 0]
        attack_errors = reconstruction_errors[test_labels == 1]
        
        axes[0,1].hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='green')
        axes[0,1].hist(attack_errors, bins=50, alpha=0.7, label='Attack', color='red')
        axes[0,1].axvline(self.threshold, color='black', linestyle='--', label='Threshold')
        axes[0,1].set_title('Reconstruction Error Distribution')
        axes[0,1].set_xlabel('Reconstruction Error')
        axes[0,1].set_ylabel('Frequency')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        # ROC Curve
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(test_labels, reconstruction_errors)
        axes[1,0].plot(fpr, tpr, color='blue', linewidth=2)
        axes[1,0].plot([0, 1], [0, 1], 'k--')
        axes[1,0].set_title('ROC Curve')
        axes[1,0].set_xlabel('False Positive Rate')
        axes[1,0].set_ylabel('True Positive Rate')
        axes[1,0].grid(True)
        
        # Confusion Matrix
        predictions = (reconstruction_errors > self.threshold).astype(int)
        cm = confusion_matrix(test_labels, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Attack'], 
                   yticklabels=['Normal', 'Attack'], ax=axes[1,1])
        axes[1,1].set_title('Confusion Matrix')
        
        plt.tight_layout()
        plt.savefig('ddos_detection_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("📊 Results saved to 'ddos_detection_results.png'")

def main():
    """Main execution function"""
    print("🛡️ Deep Learning WAF for Zero-Day DDoS Detection")
    print("=" * 60)
    
    # Initialize detector
    detector = DDoSDetector()
    
    # Load and preprocess data
    data = detector.load_and_preprocess_data('Flooding_Based_DDoS_Multi-class_Dataset.csv')
    train_normal, val_normal, test_features, test_labels, original_labels = data
    
    # Create model
    detector.create_model(input_dim=train_normal.shape[1])
    
    # Train model
    train_losses, val_losses = detector.train_model(train_normal, val_normal, epochs=100)
    
    # Find threshold
    val_errors = detector.find_threshold(val_normal)
    
    # Evaluate model
    reconstruction_errors, predictions = detector.evaluate_model(
        test_features, test_labels, original_labels
    )
    
    # Plot results
    detector.plot_results(train_losses, val_losses, reconstruction_errors, test_labels)
    
    print("\n🎉 Zero-Day DDoS Detection System Ready!")
    print("💾 Model saved as 'best_autoencoder.pth'")

if __name__ == "__main__":
    main()
