#!/usr/bin/env bash
# Render.com build script

set -o errexit  # Exit on error

echo "🚀 Starting HaorCast build..."

# Install Python dependencies
echo "📦 Installing dependencies..."
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements-render.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p static/results
mkdir -p checkpoints

echo "✅ Build completed successfully!"
