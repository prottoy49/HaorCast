#!/usr/bin/env bash
# Render.com build script

set -o errexit  # Exit on error

echo "🚀 Starting HaorCast build..."

# Install Python dependencies
echo "📦 Installing dependencies..."
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu" "torchvision==0.20.1+cpu"
pip install -r requirements-render.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p static/results
mkdir -p static/models
mkdir -p checkpoints
python export_pnet_onnx.py

echo "✅ Build completed successfully!"
