#!/usr/bin/env bash
# Render.com build script

set -o errexit  # Exit on error

echo "🚀 Starting HaorCast build..."

# Install Python dependencies
echo "📦 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements-render.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p static/results
mkdir -p checkpoints

# Authenticate Google Earth Engine (using service account)
echo "🔐 Setting up Google Earth Engine..."
if [ -f "earth-engine-service-account.json" ]; then
    earthengine authenticate --authorization-code=$(cat earth-engine-service-account.json)
else
    echo "⚠️  Warning: earth-engine-service-account.json not found. Manual authentication may be required."
fi

echo "✅ Build completed successfully!"
