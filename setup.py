#!/usr/bin/env python3
"""
Quick Setup Script for DDoS Detection WAF
Verifies installation and runs basic tests
"""

import sys
import subprocess
import importlib

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'torch', 'pandas', 'numpy', 'sklearn', 
        'matplotlib', 'seaborn', 'tqdm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                importlib.import_module('sklearn')
            else:
                importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package}")
    
    return missing_packages

def install_missing_packages(packages):
    """Install missing packages"""
    if packages:
        print(f"\n📦 Installing missing packages: {', '.join(packages)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + packages)
        print("✅ Installation complete!")

def verify_files():
    """Verify all required files exist"""
    required_files = [
        'ddos_autoencoder.py',
        'ddos_gui.py', 
        'best_autoencoder.pth',
        'Flooding_Based_DDoS_Multi-class_Dataset.csv'
    ]
    
    missing_files = []
    for file in required_files:
        try:
            with open(file, 'r'):
                print(f"✅ {file}")
        except FileNotFoundError:
            missing_files.append(file)
            print(f"❌ {file}")
    
    return missing_files

def main():
    """Main setup function"""
    print("🛡️ DDoS Detection WAF - Setup Verification")
    print("=" * 50)
    
    print("\n📋 Checking dependencies...")
    missing_deps = check_dependencies()
    
    if missing_deps:
        install_missing_packages(missing_deps)
    
    print("\n📁 Checking required files...")
    missing_files = verify_files()
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        print("Please ensure all files are in the project directory.")
        return False
    
    print("\n🎉 Setup verification complete!")
    print("\n🚀 Ready to run:")
    print("   Training: python ddos_autoencoder.py")
    print("   GUI:      python ddos_gui.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)