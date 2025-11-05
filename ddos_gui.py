#!/usr/bin/env python3
"""
DDoS Detection GUI - Interactive Web Application Firewall Dashboard
Real-time Deep Learning Anomaly Detection System
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
from threading import Thread
import time
import random
from datetime import datetime
import pickle
import os

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DeepAutoencoder(nn.Module):
    """Deep Autoencoder Model (same as training)"""
    def __init__(self, input_dim=25):
        super(DeepAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class DDoSDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🛡️ Deep Learning WAF - DDoS Detection System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#2c3e50')
        
        # Load model and scaler
        self.model = None
        self.scaler = None
        self.threshold = None
        self.dataset = None
        self.feature_names = None
        self.is_monitoring = False
        
        # Style configuration
        self.setup_styles()
        
        # Initialize GUI
        self.create_gui()
        
        # Load trained model
        self.load_model()
        
        # Detection statistics
        self.total_requests = 0
        self.blocked_attacks = 0
        self.allowed_normal = 0
        self.detection_history = []
        
    def setup_styles(self):
        """Configure GUI styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure custom styles
        style.configure('Title.TLabel', 
                       font=('Arial', 16, 'bold'), 
                       foreground='#ecf0f1', 
                       background='#2c3e50')
        
        style.configure('Header.TLabel', 
                       font=('Arial', 12, 'bold'), 
                       foreground='#3498db', 
                       background='#34495e')
        
        style.configure('Status.TLabel', 
                       font=('Arial', 10), 
                       foreground='#ecf0f1', 
                       background='#34495e')
        
        style.configure('Success.TLabel', 
                       font=('Arial', 10, 'bold'), 
                       foreground='#27ae60', 
                       background='#34495e')
        
        style.configure('Warning.TLabel', 
                       font=('Arial', 10, 'bold'), 
                       foreground='#e74c3c', 
                       background='#34495e')
        
    def create_gui(self):
        """Create the main GUI interface"""
        # Main title
        title_frame = tk.Frame(self.root, bg='#2c3e50')
        title_frame.pack(fill='x', pady=10)
        
        title_label = ttk.Label(title_frame, 
                               text="🛡️ Deep Learning Web Application Firewall", 
                               style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame, 
                                  text="Zero-Day DDoS Detection System", 
                                  style='Header.TLabel')
        subtitle_label.pack()
        
        # Create main container
        main_container = tk.Frame(self.root, bg='#2c3e50')
        main_container.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Left panel - Controls and Status
        self.create_control_panel(main_container)
        
        # Right panel - Visualization and Results
        self.create_visualization_panel(main_container)
        
        # Bottom panel - Detection Log
        self.create_log_panel(main_container)
        
    def create_control_panel(self, parent):
        """Create the control panel"""
        control_frame = tk.Frame(parent, bg='#34495e', relief='raised', bd=2)
        control_frame.pack(side='left', fill='y', padx=5, pady=5)
        control_frame.config(width=400)
        control_frame.pack_propagate(False)
        
        # System Status Section
        status_frame = tk.LabelFrame(control_frame, text="🔍 System Status", 
                                   bg='#34495e', fg='#ecf0f1', font=('Arial', 11, 'bold'))
        status_frame.pack(fill='x', padx=10, pady=5)
        
        self.model_status = ttk.Label(status_frame, text="Model: Loading...", style='Status.TLabel')
        self.model_status.pack(anchor='w', padx=5, pady=2)
        
        self.threshold_status = ttk.Label(status_frame, text="Threshold: N/A", style='Status.TLabel')
        self.threshold_status.pack(anchor='w', padx=5, pady=2)
        
        self.dataset_status = ttk.Label(status_frame, text="Dataset: Not loaded", style='Status.TLabel')
        self.dataset_status.pack(anchor='w', padx=5, pady=2)
        
        # Quick Test Section
        test_frame = tk.LabelFrame(control_frame, text="⚡ Quick Test", 
                                 bg='#34495e', fg='#ecf0f1', font=('Arial', 11, 'bold'))
        test_frame.pack(fill='x', padx=10, pady=5)
        
        # Test buttons
        test_btn_frame = tk.Frame(test_frame, bg='#34495e')
        test_btn_frame.pack(fill='x', padx=5, pady=5)
        
        self.test_normal_btn = tk.Button(test_btn_frame, text="🟢 Test Normal Traffic", 
                                       command=self.test_normal_traffic,
                                       bg='#27ae60', fg='white', font=('Arial', 10, 'bold'),
                                       relief='raised', bd=2)
        self.test_normal_btn.pack(fill='x', pady=2)
        
        self.test_attack_btn = tk.Button(test_btn_frame, text="🔴 Test Attack Traffic", 
                                       command=self.test_attack_traffic,
                                       bg='#e74c3c', fg='white', font=('Arial', 10, 'bold'),
                                       relief='raised', bd=2)
        self.test_attack_btn.pack(fill='x', pady=2)
        
        self.test_random_btn = tk.Button(test_btn_frame, text="🎲 Test Random Sample", 
                                       command=self.test_random_sample,
                                       bg='#3498db', fg='white', font=('Arial', 10, 'bold'),
                                       relief='raised', bd=2)
        self.test_random_btn.pack(fill='x', pady=2)
        
        # Real-time Monitoring Section
        monitor_frame = tk.LabelFrame(control_frame, text="📡 Real-time Monitoring", 
                                    bg='#34495e', fg='#ecf0f1', font=('Arial', 11, 'bold'))
        monitor_frame.pack(fill='x', padx=10, pady=5)
        
        self.start_monitor_btn = tk.Button(monitor_frame, text="▶️ Start Monitoring", 
                                         command=self.toggle_monitoring,
                                         bg='#f39c12', fg='white', font=('Arial', 10, 'bold'),
                                         relief='raised', bd=2)
        self.start_monitor_btn.pack(fill='x', padx=5, pady=5)
        
        # Statistics Section
        stats_frame = tk.LabelFrame(control_frame, text="📊 Detection Statistics", 
                                  bg='#34495e', fg='#ecf0f1', font=('Arial', 11, 'bold'))
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        self.total_requests_label = ttk.Label(stats_frame, text="Total Requests: 0", style='Status.TLabel')
        self.total_requests_label.pack(anchor='w', padx=5, pady=2)
        
        self.blocked_attacks_label = ttk.Label(stats_frame, text="Blocked Attacks: 0", style='Warning.TLabel')
        self.blocked_attacks_label.pack(anchor='w', padx=5, pady=2)
        
        self.allowed_normal_label = ttk.Label(stats_frame, text="Allowed Normal: 0", style='Success.TLabel')
        self.allowed_normal_label.pack(anchor='w', padx=5, pady=2)
        
        self.accuracy_label = ttk.Label(stats_frame, text="Accuracy: N/A", style='Header.TLabel')
        self.accuracy_label.pack(anchor='w', padx=5, pady=2)
        
        # Control buttons
        control_btn_frame = tk.Frame(control_frame, bg='#34495e')
        control_btn_frame.pack(fill='x', padx=10, pady=10)
        
        clear_btn = tk.Button(control_btn_frame, text="🗑️ Clear Stats", 
                            command=self.clear_statistics,
                            bg='#95a5a6', fg='white', font=('Arial', 9),
                            relief='raised', bd=1)
        clear_btn.pack(side='left', padx=2)
        
        export_btn = tk.Button(control_btn_frame, text="💾 Export Log", 
                             command=self.export_log,
                             bg='#95a5a6', fg='white', font=('Arial', 9),
                             relief='raised', bd=1)
        export_btn.pack(side='right', padx=2)
        
    def create_visualization_panel(self, parent):
        """Create the visualization panel"""
        viz_frame = tk.Frame(parent, bg='#34495e', relief='raised', bd=2)
        viz_frame.pack(side='left', fill='both', expand=True, padx=5, pady=5)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(viz_frame)
        notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Real-time Detection Tab
        self.realtime_frame = tk.Frame(notebook, bg='#34495e')
        notebook.add(self.realtime_frame, text="📈 Real-time Detection")
        
        # Create real-time plot
        self.create_realtime_plot()
        
        # Detection Results Tab
        self.results_frame = tk.Frame(notebook, bg='#34495e')
        notebook.add(self.results_frame, text="🎯 Detection Results")
        
        # Create results display
        self.create_results_display()
        
        # Model Analysis Tab
        self.analysis_frame = tk.Frame(notebook, bg='#34495e')
        notebook.add(self.analysis_frame, text="🔬 Model Analysis")
        
        # Create model analysis
        self.create_analysis_display()
        
    def create_realtime_plot(self):
        """Create real-time detection visualization"""
        self.fig, self.ax = plt.subplots(figsize=(8, 6), facecolor='#34495e')
        self.ax.set_facecolor('#2c3e50')
        self.ax.set_title('Real-time DDoS Detection', color='#ecf0f1', fontsize=14, fontweight='bold')
        self.ax.set_xlabel('Time', color='#ecf0f1')
        self.ax.set_ylabel('Reconstruction Error', color='#ecf0f1')
        self.ax.tick_params(colors='#ecf0f1')
        
        # Initialize empty data
        self.time_data = []
        self.error_data = []
        self.attack_times = []
        self.normal_times = []
        
        self.canvas = FigureCanvasTkAgg(self.fig, self.realtime_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
    def create_results_display(self):
        """Create detection results display"""
        # Results text area
        text_frame = tk.Frame(self.results_frame, bg='#34495e')
        text_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.results_text = tk.Text(text_frame, bg='#2c3e50', fg='#ecf0f1', 
                                  font=('Consolas', 10), wrap='word')
        
        scrollbar = ttk.Scrollbar(text_frame, orient='vertical', command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Add initial text
        self.results_text.insert('1.0', "🛡️ DDoS Detection Results\n" + "="*50 + "\n\n")
        self.results_text.insert('end', "Ready for detection. Click 'Quick Test' buttons to start.\n\n")
        self.results_text.config(state='disabled')
        
    def create_analysis_display(self):
        """Create model analysis display"""
        analysis_text = tk.Text(self.analysis_frame, bg='#2c3e50', fg='#ecf0f1', 
                              font=('Consolas', 10), wrap='word')
        analysis_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        analysis_info = """
🔬 Deep Autoencoder Model Analysis
=====================================

🏗️ Architecture:
   • Input Layer: 25 features
   • Encoder: 25 → 16 → 8 neurons
   • Decoder: 8 → 16 → 25 neurons
   • Total Parameters: 1,121
   • Activation: ReLU + Dropout

🎯 Training Strategy:
   • Unsupervised learning on normal traffic only
   • Zero-day detection capability
   • Binary anomaly detection (Normal vs Attack)

📊 Performance Metrics:
   • Overall Accuracy: ~92%
   • ROC-AUC Score: 0.9776
   • Attack Detection: 99% precision
   • Zero-day HTTP Flood Detection: ~46%

🛡️ WAF Integration:
   • Real-time inference capability
   • Threshold-based decision making
   • Low false positive rate
   • Fast response time (<1ms per request)

⚡ Hardware Requirements:
   • Minimal GPU/CPU usage
   • Lightweight model (1,121 parameters)
   • Suitable for edge deployment
   • GTX 1650 compatible

🔄 Detection Process:
   1. Input: Network flow features (25-dimensional)
   2. Reconstruction: Model attempts to rebuild input
   3. Error Calculation: MSE between input and output
   4. Decision: Compare error with learned threshold
   5. Action: Block (Attack) or Allow (Normal)
        """
        
        analysis_text.insert('1.0', analysis_info)
        analysis_text.config(state='disabled')
        
    def create_log_panel(self, parent):
        """Create the detection log panel"""
        log_frame = tk.LabelFrame(parent, text="📋 Detection Log", 
                                bg='#34495e', fg='#ecf0f1', font=('Arial', 11, 'bold'))
        log_frame.pack(fill='x', padx=10, pady=5)
        
        # Create log text area
        log_text_frame = tk.Frame(log_frame, bg='#34495e')
        log_text_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        self.log_text = tk.Text(log_text_frame, height=8, bg='#2c3e50', fg='#ecf0f1', 
                               font=('Consolas', 9), wrap='none')
        
        log_scrollbar_y = ttk.Scrollbar(log_text_frame, orient='vertical', command=self.log_text.yview)
        log_scrollbar_x = ttk.Scrollbar(log_frame, orient='horizontal', command=self.log_text.xview)
        
        self.log_text.configure(yscrollcommand=log_scrollbar_y.set, xscrollcommand=log_scrollbar_x.set)
        
        self.log_text.pack(side='left', fill='both', expand=True)
        log_scrollbar_y.pack(side='right', fill='y')
        log_scrollbar_x.pack(fill='x')
        
        # Add header to log
        self.log_entry("SYSTEM", "DDoS Detection System Initialized", "INFO")
        
    def load_model(self):
        """Load the trained model and preprocessor"""
        try:
            # Load model
            self.model = DeepAutoencoder(input_dim=25)
            if os.path.exists('best_autoencoder.pth'):
                self.model.load_state_dict(torch.load('best_autoencoder.pth', map_location='cpu'))
                self.model.eval()
                
                # Load dataset and create scaler
                if os.path.exists('Flooding_Based_DDoS_Multi-class_Dataset.csv'):
                    self.dataset = pd.read_csv('Flooding_Based_DDoS_Multi-class_Dataset.csv')
                    
                    # Recreate scaler from normal data with proper column names
                    normal_data = self.dataset[self.dataset['Label'] == 'Normal'].drop('Label', axis=1)
                    self.scaler = StandardScaler()
                    self.scaler.fit(normal_data)
                    
                    # Store feature names for consistent prediction
                    self.feature_names = normal_data.columns.tolist()
                    
                    # Set threshold (from training)
                    self.threshold = 0.908318  # From training results
                    
                    # Update status
                    self.model_status.config(text="Model: ✅ Loaded Successfully")
                    self.threshold_status.config(text=f"Threshold: {self.threshold:.6f}")
                    self.dataset_status.config(text=f"Dataset: {len(self.dataset)} samples")
                    
                    self.log_entry("SYSTEM", "Model and dataset loaded successfully", "SUCCESS")
                else:
                    self.model_status.config(text="Model: ❌ Dataset not found")
                    self.log_entry("SYSTEM", "Dataset file not found", "ERROR")
            else:
                self.model_status.config(text="Model: ❌ Model file not found")
                self.log_entry("SYSTEM", "Model file not found", "ERROR")
                
        except Exception as e:
            self.model_status.config(text="Model: ❌ Load Error")
            self.log_entry("SYSTEM", f"Error loading model: {str(e)}", "ERROR")
            
    def predict_sample(self, features):
        """Predict if a sample is normal or attack"""
        try:
            if self.model is None or self.scaler is None:
                return None, None, "Model not loaded"
            
            # Ensure features are numpy array and correct dtype
            features = np.array(features, dtype=np.float32)
            
            # Create DataFrame with proper column names to match scaler training
            if hasattr(self, 'feature_names'):
                features_df = pd.DataFrame([features], columns=self.feature_names)
                features_scaled = self.scaler.transform(features_df).astype(np.float32)
            else:
                # Fallback - suppress warnings and transform directly
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    features_scaled = self.scaler.transform(features.reshape(1, -1)).astype(np.float32)
            
            # Get reconstruction error
            with torch.no_grad():
                features_tensor = torch.FloatTensor(features_scaled)
                reconstructed = self.model(features_tensor)
                mse = torch.mean((features_tensor - reconstructed) ** 2, dim=1).item()
            
            # Make prediction
            is_attack = mse > self.threshold
            confidence = abs(mse - self.threshold) / self.threshold * 100
            
            return is_attack, mse, confidence
            
        except Exception as e:
            return None, None, f"Prediction error: {str(e)}"
    
    def test_normal_traffic(self):
        """Test with a normal traffic sample"""
        if self.dataset is None:
            messagebox.showerror("Error", "Dataset not loaded!")
            return
            
        try:
            # Get random normal sample
            normal_samples = self.dataset[self.dataset['Label'] == 'Normal']
            if len(normal_samples) == 0:
                messagebox.showerror("Error", "No normal samples found!")
                return
                
            sample = normal_samples.sample(1).iloc[0]
            features = sample.drop('Label').values.astype(np.float32)  # Ensure float32
            
            # Predict
            is_attack, error, confidence = self.predict_sample(features)
            
            if is_attack is not None:
                # Update statistics
                self.total_requests += 1
                if not is_attack:
                    self.allowed_normal += 1
                
                # Log result
                status = "🔴 BLOCKED (False Positive)" if is_attack else "✅ ALLOWED"
                self.log_entry("TEST", f"Normal Traffic → {status} (Error: {error:.6f})", 
                             "WARNING" if is_attack else "SUCCESS")
                
                # Update results display
                self.update_results_display("Normal Traffic Test", is_attack, error, confidence, features)
                
                # Update visualization
                self.update_realtime_plot(error, is_attack)
                
                # Update statistics display
                self.update_statistics_display()
                
        except Exception as e:
            messagebox.showerror("Error", f"Test failed: {str(e)}")
            self.log_entry("ERROR", f"Normal test failed: {str(e)}", "ERROR")
            
    def test_attack_traffic(self):
        """Test with an attack traffic sample"""
        if self.dataset is None:
            messagebox.showerror("Error", "Dataset not loaded!")
            return
            
        try:
            # Get random attack sample (prefer HTTP Flooding for zero-day test)
            attack_samples = self.dataset[self.dataset['Label'] != 'Normal']
            if len(attack_samples) == 0:
                messagebox.showerror("Error", "No attack samples found!")
                return
                
            sample = attack_samples.sample(1).iloc[0]
            features = sample.drop('Label').values.astype(np.float32)  # Ensure float32
            actual_label = sample['Label']
            
            # Predict
            is_attack, error, confidence = self.predict_sample(features)
            
            if is_attack is not None:
                # Update statistics
                self.total_requests += 1
                if is_attack:
                    self.blocked_attacks += 1
                
                # Log result
                status = "✅ BLOCKED" if is_attack else "🔴 MISSED (False Negative)"
                self.log_entry("TEST", f"{actual_label} → {status} (Error: {error:.6f})", 
                             "SUCCESS" if is_attack else "WARNING")
                
                # Update results display
                self.update_results_display(f"{actual_label} Test", is_attack, error, confidence, features)
                
                # Update visualization
                self.update_realtime_plot(error, is_attack)
                
                # Update statistics display
                self.update_statistics_display()
                
        except Exception as e:
            messagebox.showerror("Error", f"Test failed: {str(e)}")
            self.log_entry("ERROR", f"Attack test failed: {str(e)}", "ERROR")
    
    def test_random_sample(self):
        """Test with a random sample from the dataset"""
        if self.dataset is None:
            messagebox.showerror("Error", "Dataset not loaded!")
            return
            
        try:
            # Get random sample
            sample = self.dataset.sample(1).iloc[0]
            features = sample.drop('Label').values.astype(np.float32)  # Ensure float32
            actual_label = sample['Label']
            is_actual_attack = actual_label != 'Normal'
            
            # Predict
            is_attack, error, confidence = self.predict_sample(features)
            
            if is_attack is not None:
                # Update statistics
                self.total_requests += 1
                if is_attack and is_actual_attack:
                    self.blocked_attacks += 1
                elif not is_attack and not is_actual_attack:
                    self.allowed_normal += 1
                
                # Determine result status
                if is_actual_attack and is_attack:
                    status = "✅ CORRECTLY BLOCKED"
                    log_type = "SUCCESS"
                elif not is_actual_attack and not is_attack:
                    status = "✅ CORRECTLY ALLOWED"
                    log_type = "SUCCESS"
                elif is_actual_attack and not is_attack:
                    status = "🔴 MISSED ATTACK"
                    log_type = "WARNING"
                else:
                    status = "🔴 FALSE POSITIVE"
                    log_type = "WARNING"
                
                # Log result
                self.log_entry("RANDOM", f"{actual_label} → {status} (Error: {error:.6f})", log_type)
                
                # Update results display
                self.update_results_display(f"Random Test: {actual_label}", is_attack, error, confidence, features)
                
                # Update visualization
                self.update_realtime_plot(error, is_attack)
                
                # Update statistics display
                self.update_statistics_display()
                
        except Exception as e:
            messagebox.showerror("Error", f"Test failed: {str(e)}")
            self.log_entry("ERROR", f"Random test failed: {str(e)}", "ERROR")
    
    def toggle_monitoring(self):
        """Start/stop real-time monitoring simulation"""
        if not self.is_monitoring:
            self.is_monitoring = True
            self.start_monitor_btn.config(text="⏸️ Stop Monitoring", bg='#e74c3c')
            self.log_entry("MONITOR", "Real-time monitoring started", "INFO")
            
            # Start monitoring thread
            self.monitor_thread = Thread(target=self.monitoring_loop, daemon=True)
            self.monitor_thread.start()
        else:
            self.is_monitoring = False
            self.start_monitor_btn.config(text="▶️ Start Monitoring", bg='#f39c12')
            self.log_entry("MONITOR", "Real-time monitoring stopped", "INFO")
    
    def monitoring_loop(self):
        """Simulate real-time traffic monitoring"""
        while self.is_monitoring:
            try:
                if self.dataset is not None:
                    # Simulate incoming traffic (random sample)
                    sample = self.dataset.sample(1).iloc[0]
                    features = sample.drop('Label').values.astype(np.float32)  # Ensure float32
                    actual_label = sample['Label']
                    is_actual_attack = actual_label != 'Normal'
                    
                    # Predict
                    is_attack, error, confidence = self.predict_sample(features)
                    
                    if is_attack is not None:
                        # Update statistics
                        self.total_requests += 1
                        if is_attack and is_actual_attack:
                            self.blocked_attacks += 1
                        elif not is_attack and not is_actual_attack:
                            self.allowed_normal += 1
                        
                        # Update visualization
                        self.root.after(0, lambda: self.update_realtime_plot(error, is_attack))
                        self.root.after(0, self.update_statistics_display)
                        
                        # Log occasionally
                        if random.random() < 0.1:  # 10% chance to log
                            action = "BLOCKED" if is_attack else "ALLOWED"
                            self.root.after(0, lambda: self.log_entry("MONITOR", 
                                          f"{actual_label} → {action} (Error: {error:.6f})", 
                                          "INFO"))
                
                # Wait before next check
                time.sleep(0.5)  # Check every 500ms
                
            except Exception as e:
                self.root.after(0, lambda: self.log_entry("MONITOR", f"Monitor error: {str(e)}", "ERROR"))
                break
    
    def update_results_display(self, test_type, is_attack, error, confidence, features):
        """Update the results display with detection information"""
        self.results_text.config(state='normal')
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        result_text = f"\n[{timestamp}] {test_type}\n"
        result_text += "─" * 50 + "\n"
        result_text += f"🎯 Prediction: {'🔴 ATTACK DETECTED' if is_attack else '✅ NORMAL TRAFFIC'}\n"
        result_text += f"📊 Reconstruction Error: {error:.6f}\n"
        result_text += f"📈 Confidence: {confidence:.2f}%\n"
        result_text += f"🔧 Threshold: {self.threshold:.6f}\n"
        result_text += f"🔢 Features: {len(features)} dimensions\n"
        result_text += f"🎲 Sample values: {features[:5].round(3).tolist()}...\n\n"
        
        self.results_text.insert('end', result_text)
        self.results_text.see('end')
        self.results_text.config(state='disabled')
    
    def update_realtime_plot(self, error, is_attack):
        """Update the real-time visualization"""
        try:
            current_time = len(self.time_data)
            self.time_data.append(current_time)
            self.error_data.append(error)
            
            if is_attack:
                self.attack_times.append(current_time)
            else:
                self.normal_times.append(current_time)
            
            # Keep only last 50 points
            if len(self.time_data) > 50:
                self.time_data = self.time_data[-50:]
                self.error_data = self.error_data[-50:]
                
                # Adjust attack/normal times
                cutoff = min(self.time_data)
                self.attack_times = [t for t in self.attack_times if t >= cutoff]
                self.normal_times = [t for t in self.normal_times if t >= cutoff]
            
            # Clear and redraw
            self.ax.clear()
            self.ax.set_facecolor('#2c3e50')
            self.ax.set_title('Real-time DDoS Detection', color='#ecf0f1', fontsize=14, fontweight='bold')
            self.ax.set_xlabel('Time', color='#ecf0f1')
            self.ax.set_ylabel('Reconstruction Error', color='#ecf0f1')
            self.ax.tick_params(colors='#ecf0f1')
            
            # Plot error line
            if len(self.time_data) > 1:
                self.ax.plot(self.time_data, self.error_data, color='#3498db', linewidth=2, label='Reconstruction Error')
            
            # Plot threshold line
            if len(self.time_data) > 0:
                self.ax.axhline(y=self.threshold, color='#f39c12', linestyle='--', linewidth=2, label='Threshold')
            
            # Scatter points for attacks and normal
            if self.attack_times:
                attack_errors = [self.error_data[self.time_data.index(t)] for t in self.attack_times if t in self.time_data]
                if attack_errors:
                    self.ax.scatter(self.attack_times, attack_errors, color='#e74c3c', s=100, 
                                  marker='X', label='Attack Detected', alpha=0.8)
            
            if self.normal_times:
                normal_errors = [self.error_data[self.time_data.index(t)] for t in self.normal_times if t in self.time_data]
                if normal_errors:
                    self.ax.scatter(self.normal_times, normal_errors, color='#27ae60', s=60, 
                                  marker='o', label='Normal Traffic', alpha=0.8)
            
            # Style
            self.ax.legend(facecolor='#34495e', edgecolor='#ecf0f1', labelcolor='#ecf0f1')
            self.ax.grid(True, alpha=0.3, color='#7f8c8d')
            self.ax.set_facecolor('#2c3e50')
            
            self.canvas.draw()
            
        except Exception as e:
            print(f"Plot update error: {str(e)}")
    
    def update_statistics_display(self):
        """Update the statistics display"""
        try:
            self.total_requests_label.config(text=f"Total Requests: {self.total_requests}")
            self.blocked_attacks_label.config(text=f"Blocked Attacks: {self.blocked_attacks}")
            self.allowed_normal_label.config(text=f"Allowed Normal: {self.allowed_normal}")
            
            # Calculate accuracy if we have data
            if self.total_requests > 0:
                accuracy = (self.blocked_attacks + self.allowed_normal) / self.total_requests * 100
                self.accuracy_label.config(text=f"Accuracy: {accuracy:.1f}%")
            
        except Exception as e:
            print(f"Statistics update error: {str(e)}")
    
    def log_entry(self, source, message, level):
        """Add entry to the detection log"""
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Color coding
            color_map = {
                'SUCCESS': '#27ae60',
                'WARNING': '#f39c12', 
                'ERROR': '#e74c3c',
                'INFO': '#3498db'
            }
            
            log_line = f"[{timestamp}] [{source:8s}] {message}\n"
            
            self.log_text.config(state='normal')
            self.log_text.insert('end', log_line)
            
            # Color the line
            line_start = self.log_text.index('end-2c linestart')
            line_end = self.log_text.index('end-2c lineend')
            
            tag_name = f"{level}_{timestamp}"
            self.log_text.tag_add(tag_name, line_start, line_end)
            self.log_text.tag_config(tag_name, foreground=color_map.get(level, '#ecf0f1'))
            
            self.log_text.see('end')
            self.log_text.config(state='disabled')
            
            # Keep log size manageable
            lines = int(self.log_text.index('end-1c').split('.')[0])
            if lines > 200:
                self.log_text.config(state='normal')
                self.log_text.delete('1.0', '50.0')
                self.log_text.config(state='disabled')
                
        except Exception as e:
            print(f"Log error: {str(e)}")
    
    def clear_statistics(self):
        """Clear all statistics and logs"""
        if messagebox.askyesno("Confirm", "Clear all statistics and logs?"):
            self.total_requests = 0
            self.blocked_attacks = 0
            self.allowed_normal = 0
            self.detection_history = []
            
            # Clear displays
            self.update_statistics_display()
            
            self.log_text.config(state='normal')
            self.log_text.delete('1.0', 'end')
            self.log_text.config(state='disabled')
            
            self.results_text.config(state='normal')
            self.results_text.delete('1.0', 'end')
            self.results_text.insert('1.0', "🛡️ DDoS Detection Results\n" + "="*50 + "\n\n")
            self.results_text.insert('end', "Statistics cleared. Ready for new detections.\n\n")
            self.results_text.config(state='disabled')
            
            # Clear plot data
            self.time_data = []
            self.error_data = []
            self.attack_times = []
            self.normal_times = []
            
            self.log_entry("SYSTEM", "Statistics and logs cleared", "INFO")
    
    def export_log(self):
        """Export detection log to file"""
        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                title="Export Detection Log"
            )
            
            if filename:
                log_content = self.log_text.get('1.0', 'end')
                with open(filename, 'w') as f:
                    f.write("DDoS Detection System - Log Export\n")
                    f.write("=" * 50 + "\n")
                    f.write(f"Export Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(f"Total Requests: {self.total_requests}\n")
                    f.write(f"Blocked Attacks: {self.blocked_attacks}\n")
                    f.write(f"Allowed Normal: {self.allowed_normal}\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(log_content)
                
                messagebox.showinfo("Success", f"Log exported to: {filename}")
                self.log_entry("SYSTEM", f"Log exported to {filename}", "INFO")
                
        except Exception as e:
            messagebox.showerror("Error", f"Export failed: {str(e)}")

def main():
    """Main function to run the GUI"""
    root = tk.Tk()
    app = DDoSDetectorGUI(root)
    
    # Center window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (1400 // 2)
    y = (root.winfo_screenheight() // 2) - (900 // 2)
    root.geometry(f"1400x900+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    main()
