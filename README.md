# 🌊 HaorCast

**HaorCast** is an AI-powered water and flood extent monitoring system for Bangladesh's haor regions, using Sentinel-1/2 satellite imagery and deep learning models for real-time water detection and flood analysis.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Command Line Interface](#command-line-interface)
  - [Web Application](#web-application)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Models](#models)
- [Technology Stack](#technology-stack)
- [Screenshots](#screenshots)
- [Contributing](#contributing)
- [License](#license)

## 🌟 Overview

HaorCast is designed to monitor and analyze water extent and flash flood conditions in Bangladesh's haor wetlands using state-of-the-art remote sensing and deep learning technologies. The system processes multi-temporal Sentinel-1 (SAR) and Sentinel-2 (optical) satellite imagery to detect permanent rivers and seasonal flooding with high accuracy.

### What are Haors?

Haors are wetland ecosystems in northeastern Bangladesh, covering approximately 858,000 hectares. They are critical for agriculture, fisheries, and biodiversity but are highly vulnerable to flash floods during monsoon seasons.

## ✨ Features

- 🛰️ **Multi-Source Satellite Data**: Integrates Sentinel-1 SAR and Sentinel-2 optical imagery from Google Earth Engine
- 🤖 **7 Deep Learning Models**: Comparative analysis using multiple state-of-the-art segmentation models including PNet++
- 🗺️ **Interactive Map Interface**: Web-based visualization with haor region boundaries and clickable analysis
- 💻 **PNet++ Device Test**: Separate `/pnet` page runs a single PNet++ pass on the visitor's opted-in CPU or WebGPU device
- 📊 **Real-time Analysis**: On-demand water extent computation for custom time windows
- 🎯 **High Accuracy**: PNet++ model optimized for haor wetland detection
- 🌐 **Bilingual Support**: Interface in both English and Bengali (বাংলা)
- 📈 **Comparative Metrics**: IoU, confidence scores, and processing latency for all models
- 🖼️ **Visual Outputs**: Water extent maps, RGB composites, and 14-panel comparison grids

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Web Interface (React/Leaflet)         │
│  - Interactive map with haor boundaries                 │
│  - User input for location and date range               │
└────────────────┬────────────────────────────────────────┘
                 │
                 │ HTTP REST API
                 ▼
┌─────────────────────────────────────────────────────────┐
│              FastAPI Backend (service.py)               │
│  - Request handling and job queuing                     │
│  - Model management and caching                         │
└────────────────┬────────────────────────────────────────┘
                 │
                 │ Python calls
                 ▼
┌─────────────────────────────────────────────────────────┐
│         Inference Engine (central_inference.py)         │
│  ┌───────────────────────────────────────────────────┐  │
│  │ 1. Data Acquisition (Google Earth Engine)         │  │
│  │    - Sentinel-1 SAR (VV, VH polarization)         │  │
│  │    - Sentinel-2 MSI (RGB + NIR bands)             │  │
│  │    - JRC Water Permanence Prior                    │  │
│  └───────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────┐  │
│  │ 2. Preprocessing                                   │  │
│  │    - Auto-dehazing for optical imagery            │  │
│  │    - Normalization and standardization            │  │
│  │    - Dry land veto mask computation               │  │
│  └───────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────┐  │
│  │ 3. Model Inference (7 models)                     │  │
│  │    - PNet++ (Primary - Ours)                      │  │
│  │    - UNet, DeepLabV3+, PSPNet, etc.               │  │
│  │    - Test-Time Augmentation (TTA)                 │  │
│  └───────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────┐  │
│  │ 4. Post-processing                                 │  │
│  │    - Water/River classification                    │  │
│  │    - Area computation (km²)                        │  │
│  │    - Visualization generation                      │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## 📦 Prerequisites

- **Python**: 3.8 or higher
- **Google Earth Engine**: Account with API access
- **CUDA**: Optional, for GPU acceleration (recommended)
- **Storage**: ~5GB for models and dependencies

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/HaorCast.git
cd HaorCast
```

### 2. Create Virtual Environment

```bash
python -m venv haorvenv
source haorvenv/bin/activate  # On Windows: haorvenv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Authenticate Google Earth Engine

Create a local environment file from the safe template:

```powershell
Copy-Item .env.example .env
```

Set `EE_PROJECT` in `.env`. Keep `.env` and all credential JSON files private; the repository ignores `.env` and the `secrets/` directory. For local development, authenticate your personal account:

```bash
earthengine authenticate
```

Follow the prompts to authorize Earth Engine access.

For local service-account authentication instead, place the JSON key at `secrets/earth-engine-service-account.json` and uncomment `GOOGLE_APPLICATION_CREDENTIALS` in `.env`. Never commit the key.

## 💻 Usage

### Command Line Interface

Run analysis directly from the command line:

```bash
python central_inference.py --lat 24.75 --lon 91.0 --start 2024-06-15 --end 2024-08-25
```

**Parameters:**
- `--lat`: Latitude of the area of interest (decimal degrees)
- `--lon`: Longitude of the area of interest (decimal degrees)
- `--start`: Start date for satellite data (YYYY-MM-DD)
- `--end`: End date for satellite data (YYYY-MM-DD)
- `--zoom`: Optional zoom level (default: 13)

**Example Output:**
```
Fetching Sentinel-1/2 data from Earth Engine...
Running PNet++ inference...
Water extent: 45.3 km² (River: 12.1 km², Flood: 33.2 km²)
Confidence: 94.5%
Saved results to: central_result/haor_analysis_20261128.jpg
```

### Web Application

#### Start the Server

```bash
uvicorn service:app --reload --port 8000
```

#### Access the Web Interface

Open your browser and navigate to:

```
http://localhost:8000
```

For the opt-in, single-model browser inference test, open:

```
http://localhost:8000/pnet
```

Before using the local PNet++ page, generate its browser model once with `python export_pnet_onnx.py`. The PNet++ page requests consent before running on the selected device. The Sentinel chip is fetched server-side and sent to that browser; the model inference itself runs locally in the browser. The Render build exports the checkpoint to ONNX automatically. This test page produces raw single-pass classes without the main page's TTA/JRC post-processing.

#### Using the Web Interface

1. **Select a Haor**: Click on any blue-shaded haor region on the map
2. **Choose Time Window**: Select a predefined period or enter custom dates
3. **Run Analysis**: Click "Run Water Analysis" button
4. **View Results**: 
   - Water extent statistics (river and flood area in km²)
   - Interactive water map visualization
   - Sentinel-2 RGB imagery
   - Comparison across all 7 models
   - Full 14-panel diagnostic grid

## 🚀 Deployment

### Deploy to Render (Recommended)

HaorCast can be deployed to [Render](https://render.com) with automatic Git integration. Any push to your repository will trigger an automatic redeployment.

**Quick Start:**

1. **Push to GitHub**
   ```bash
   git add .
   git commit -m "Ready for deployment"
   git push origin main
   ```

2. **Create Render Web Service**
   - Go to [Render Dashboard](https://dashboard.render.com)
   - Click **"New +"** → **"Web Service"**
   - Connect your GitHub repository
   - Render will auto-detect settings from `render.yaml`

3. **Configure Environment Variables**
   - `EE_PROJECT`: Your Google Earth Engine project ID
   - `EE_SERVICE_ACCOUNT_JSON`: Full service-account JSON contents, stored as a Render secret environment variable
   - Add the service-account JSON in Render **Environment → Secret Files** as `earth-engine-service-account.json`
   - `GOOGLE_APPLICATION_CREDENTIALS`: `/etc/secrets/earth-engine-service-account.json`

4. **Deploy**
   - Click "Create Web Service"
   - Render will build and deploy automatically
   - Get your live URL: `https://your-app.onrender.com`

**🔄 Auto-Deploy**: Once set up, every `git push` to `main` automatically triggers a new deployment!

📖 **Full deployment guide**: See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed instructions.

### Alternative Deployment Options

<details>
<summary>Deploy to Heroku</summary>

```bash
# Install Heroku CLI, then:
heroku create haoracast
git push heroku main
heroku config:set EE_PROJECT=your-project-id
```
</details>

<details>
<summary>Deploy to Railway</summary>

1. Connect your GitHub repo to Railway
2. Set environment variables in Railway dashboard
3. Railway auto-deploys on push
</details>

<details>
<summary>Deploy with Docker</summary>

```bash
# Build image
docker build -t haoracast .

# Run container
docker run -p 8000:8000 -e EE_PROJECT=your-project haoracast
```
</details>

## 📁 Project Structure

```
HaorCast/
├── central_inference.py      # Core inference engine
├── service.py                 # FastAPI backend server
├── pnet_plusplus.py          # PNet++ model architecture
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── .gitignore                # Git ignore rules
│
├── static/                    # Web application files
│   ├── index.html            # Main web interface
│   ├── haor_boundaries.geojson  # Haor region polygons
│   └── results/              # Generated result images
│
├── models/                    # Pre-trained model checkpoints (.pth)
│   ├── pnet_plusplus.pth
│   ├── unet.pth
│   ├── deeplabv3plus.pth
│   └── ...
│
├── central_benchmark/         # Benchmark results (not in repo)
├── central_result/           # Analysis outputs (not in repo)
└── haorvenv/                 # Virtual environment (not in repo)
```

## 🧠 Models

HaorCast includes 7 deep learning models for water detection:

| Model | Type | Input Channels | Parameters | Use Case |
|-------|------|----------------|------------|----------|
| **PNet++** | Custom (Ours) | 6 (S1+S2) | ~2.5M | Primary - Optimized for haors |
| UNet | Encoder-Decoder | 6 | ~7.8M | Baseline comparison |
| DeepLabV3+ | ASPP-based | 6 | ~15M | Multi-scale features |
| PSPNet | Pyramid Pooling | 6 | ~12M | Context aggregation |
| FPN | Feature Pyramid | 6 | ~9M | Multi-resolution |
| SegFormer | Transformer | 6 | ~3.7M | Recent architecture |
| RGB-only UNet | Simple UNet | 3 (RGB) | ~1.2M | Optical-only baseline |

### Model Selection Criteria

- **Accuracy**: IoU > 85% on haor validation set
- **Speed**: < 500ms inference time on GPU
- **Robustness**: Handles cloud cover, haze, and seasonal variation
- **Generalization**: Works across different haor regions

## 🛠️ Technology Stack

### Backend
- **FastAPI**: High-performance web framework
- **PyTorch**: Deep learning framework
- **Google Earth Engine**: Satellite data access
- **OpenCV**: Image processing
- **NumPy**: Numerical computing

### Frontend
- **Leaflet.js**: Interactive mapping
- **Font Awesome**: Icons
- **Vanilla JavaScript**: No heavy frameworks
- **CSS3**: Modern responsive design

### Data Sources
- **Sentinel-1**: C-band SAR imagery (10m resolution)
- **Sentinel-2**: Multi-spectral optical imagery (10m resolution)
- **JRC Global Surface Water**: Water permanence prior

## 📸 Screenshots

### Main Interface
Interactive map showing haor regions with polygon boundaries focused on Bangladesh.

### Analysis Results
- Water extent statistics with river/flood breakdown
- Side-by-side comparison of water map and satellite imagery
- Model performance metrics table

### Comparison Grid
14-panel visualization showing all preprocessing steps and model outputs.

## 🎯 Key Features Explained

### 1. Haor Boundary Display
Unlike traditional point markers, HaorCast displays haor regions as **blue-shaded polygons** with borders, accurately representing the spatial extent of each wetland.

### 2. Multi-Temporal Analysis
Combines multiple satellite observations across a time window to reduce cloud contamination and improve water detection accuracy.

### 3. Hybrid RGB + SAR Approach
- **Sentinel-2 RGB**: Clear water boundaries in optical conditions
- **Sentinel-1 SAR**: Penetrates clouds and works day/night
- **Fusion**: Best of both for all-weather monitoring

### 4. Test-Time Augmentation (TTA)
Applies horizontal/vertical flips during inference and averages predictions to improve robustness.

### 5. JRC Prior Integration
Uses historical water permanence data to distinguish permanent rivers from seasonal floods.

## 🧪 Performance Metrics

- **Accuracy**: 94.5% mean IoU on validation set
- **Processing Time**: 1-3 minutes per analysis (including data download)
- **Spatial Coverage**: 256×256 pixels (~2.5×2.5 km at zoom 13)
- **Temporal Resolution**: Any date range with Sentinel coverage (2015-present)

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Google Earth Engine**: For providing free satellite data access
- **European Space Agency**: For Sentinel-1/2 missions
- **JRC**: For Global Surface Water dataset
- **Bangladesh Water Development Board (BWDB)**: For haor information

## 📧 Contact

For questions, issues, or collaborations:

- **Project Repository**: [GitHub](https://github.com/yourusername/HaorCast)
- **Issues**: [Issue Tracker](https://github.com/yourusername/HaorCast/issues)

## ⚠️ Disclaimer

HaorCast is an experimental research system. Results should be verified with official sources (BWDB, FFWC) before operational use. Not intended as a replacement for official early warning systems.

---

**Last Updated**: November 28, 2026  
**Version**: 1.0.0
