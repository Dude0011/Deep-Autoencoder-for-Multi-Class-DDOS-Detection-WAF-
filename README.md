# Deep Learning WAF - DDoS Detection System

A lightweight Deep Autoencoder-based Web Application Firewall for zero-day DDoS attack detection using unsupervised machine learning.

## 🚀 Features

- **Zero-Day Detection**: Detects previously unseen DDoS attacks without prior training
- **Real-Time Processing**: <1ms inference time for live traffic analysis
- **Lightweight Architecture**: Only 1,121 parameters, suitable for edge deployment
- **Interactive GUI**: Real-time monitoring and testing interface
- **High Accuracy**: 92% overall accuracy with 0.9776 ROC-AUC score

## 📊 Performance

| Metric | Value | Description |
|--------|--------|-------------|
| Overall Accuracy | 92% | Total correct predictions |
| ROC-AUC Score | 0.9776 | Area under ROC curve |
| Attack Precision | 99% | Low false positive rate |
| Attack Recall | 91% | High attack detection rate |
| Zero-Day Detection | 46% | HTTP flood detection (unseen) |

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ddos-detection-waf
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the system**
   ```bash
   # Train the model (optional - pre-trained model included)
   python ddos_autoencoder.py
   
   # Launch interactive GUI
   python ddos_gui.py
   ```

## 🎯 Quick Start

### Training the Model
```python
python ddos_autoencoder.py
```
- Trains on normal traffic only (unsupervised learning)
- Saves model as `best_autoencoder.pth`
- Training time: ~5-10 minutes

### Using the GUI
```python
python ddos_gui.py
```
- **Quick Test Buttons**: Test with normal/attack/random samples
- **Real-Time Monitoring**: Simulate live traffic analysis
- **Performance Metrics**: View detection statistics and plots

## 📁 Project Structure

```
ddos-detection-waf/
├── ddos_autoencoder.py          # Training script
├── ddos_gui.py                  # Interactive GUI application  
├── best_autoencoder.pth         # Pre-trained model weights
├── Flooding_Based_DDoS_Multi-class_Dataset.csv  # Training dataset
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🏗️ Architecture

**Deep Autoencoder Network:**
- Input: 25 network flow features
- Encoder: 25 → 16 → 8 neurons (ReLU + Dropout)
- Decoder: 8 → 16 → 25 neurons (ReLU + Dropout + Sigmoid)
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam (lr=0.001)

## 🔬 How It Works

1. **Training Phase**: Learn normal traffic patterns using only benign samples
2. **Detection Phase**: Calculate reconstruction error for incoming traffic
3. **Decision Making**: High error = Attack, Low error = Normal
4. **Threshold**: Automatically determined from validation data (95th percentile)

## 📈 Dataset

- **Source**: Flooding-Based DDoS Multiclass Dataset (Mendeley Data, 2024)
- **Samples**: 123,707 network flows
- **Classes**: Normal, SYN Flood, ACK Flood, UDP Flood, HTTP Flood
- **Features**: 25 network flow characteristics

## 🖥️ System Requirements

**Minimum:**
- Python 3.8+
- 4GB RAM
- CPU-only operation

**Recommended:**
- Python 3.9+
- 8GB RAM  
- GPU (optional): GTX 1650 or equivalent

## ⚡ Usage Examples

### Programmatic Usage
```python
from ddos_autoencoder import DDoSDetector

# Initialize detector
detector = DDoSDetector()

# Load model and data
detector.load_and_preprocess_data('dataset.csv')
detector.create_model(input_dim=25)

# Make predictions
is_attack, error, confidence = detector.predict_sample(features)
```

### GUI Testing
1. Launch GUI: `python ddos_gui.py`
2. Click "Test Normal Traffic" - Should show ✅ ALLOWED
3. Click "Test Attack Traffic" - Should show 🔴 BLOCKED  
4. Start monitoring for continuous detection simulation

## 🔧 Configuration

Key parameters in `ddos_autoencoder.py`:
- `batch_size = 512` - Training batch size
- `epochs = 100` - Maximum training epochs
- `threshold = 0.908318` - Detection threshold (auto-calculated)

## 🚨 Detection Logic

```python
reconstruction_error = mse(input_features, reconstructed_features)

if reconstruction_error > threshold:
    return "ATTACK DETECTED - BLOCK"
else:
    return "NORMAL TRAFFIC - ALLOW"
```

## 📄 License

This project is available under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`) 
5. Open Pull Request

## 📞 Support

For questions or issues, please open an issue in the GitHub repository.

---

**Built with PyTorch • Designed for Production • Zero-Day Ready**