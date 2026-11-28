# 🚀 Deploying HaorCast to Render

This guide will help you deploy HaorCast to Render with automatic Git integration.

## 📋 Prerequisites

1. **GitHub Account** - Push your code to GitHub
2. **Render Account** - Sign up at [render.com](https://render.com)
3. **Google Earth Engine** - Service account credentials (for production)

## 🔧 Step 1: Prepare Your Repository

### 1.1 Push to GitHub

```bash
# Initialize git (if not already done)
git init
git add .
git commit -m "Initial commit - HaorCast project ready for deployment"

# Create a new repository on GitHub, then:
git remote add origin https://github.com/yourusername/HaorCast.git
git branch -M main
git push -u origin main
```

### 1.2 Verify Files

Make sure these files are in your repository:
- ✅ `requirements-render.txt` - Production dependencies
- ✅ `build.sh` - Build script
- ✅ `start.sh` - Start script
- ✅ `runtime.txt` - Python version
- ✅ `service.py` - FastAPI application
- ✅ `static/` - Frontend files
- ✅ `.gitignore` - Git ignore rules

## 🌐 Step 2: Set Up Render

### 2.1 Create New Web Service

1. Go to [Render Dashboard](https://dashboard.render.com)
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub account if not already connected
4. Select your **HaorCast** repository

### 2.2 Configure Web Service

Fill in the following settings:

| Setting | Value |
|---------|-------|
| **Name** | `haoracast` (or your preferred name) |
| **Region** | Choose closest to Bangladesh (e.g., Singapore) |
| **Branch** | `main` |
| **Runtime** | `Python 3` |
| **Build Command** | `bash build.sh` |
| **Start Command** | `bash start.sh` |
| **Instance Type** | Free (or paid for better performance) |

### 2.3 Add Environment Variables

Click **"Advanced"** and add these environment variables:

| Key | Value | Notes |
|-----|-------|-------|
| `EE_PROJECT` | `your-gee-project-id` | Your Google Earth Engine project ID |
| `PYTHON_VERSION` | `3.12.6` | Python version |
| `PORT` | `10000` | Auto-set by Render |

### 2.4 Google Earth Engine Authentication

**Option A: Service Account (Recommended for Production)**

1. In [Google Cloud Console](https://console.cloud.google.com), enable the Earth Engine API for the project and create a service account.
2. Ensure the service account is registered/authorized to use Earth Engine for that project, then download its JSON key file.
3. In Render, go to **"Environment"** → **"Secret Files"**
4. Add secret file:
   - **Filename**: `earth-engine-service-account.json`
   - **Contents**: Paste your service account JSON
5. Add environment variable:
   - **Key**: `GOOGLE_APPLICATION_CREDENTIALS`
   - **Value**: `/etc/secrets/earth-engine-service-account.json`
6. Set `EE_PROJECT` to the Google Cloud project ID used for Earth Engine.

Alternatively, set the Render environment variable `EE_SERVICE_ACCOUNT_JSON` to the complete service-account JSON contents. Keep the key only in Render's secret environment settings; never put it in the repository. When both forms are configured, `EE_SERVICE_ACCOUNT_JSON` takes precedence.

Do not run interactive `earthengine authenticate` on Render. It requires a browser-based user login and its local credentials are not a durable deployment secret. For local development, use your normal Earth Engine user authentication.

For local configuration, copy [`.env.example`](.env.example) to `.env` and set `EE_PROJECT`. `.env` is ignored by Git; keep local service-account keys under the ignored `secrets/` directory.

## 🎯 Step 3: Deploy

1. Click **"Create Web Service"**
2. Render will automatically:
   - Clone your repository
   - Run `build.sh` (install dependencies)
   - Run `start.sh` (start the server)
3. Wait for deployment (usually 5-10 minutes for first deployment)

## 🔄 Step 4: Enable Auto-Deploy from Git

**Good news!** Render automatically sets up auto-deploy. Any push to your `main` branch will trigger a new deployment.

```bash
# Make a change
git add .
git commit -m "Update feature"
git push origin main

# Render will automatically detect the push and redeploy! 🎉
```

### Configure Auto-Deploy Settings

1. In your Render service, go to **"Settings"** → **"Build & Deploy"**
2. Ensure **"Auto-Deploy"** is set to **"Yes"**
3. You can also set:
   - **Branch**: Which branch triggers deployment (default: `main`)
   - **Deploy on PR**: Deploy preview for pull requests

## 🌍 Step 5: Access Your Deployed App

Once deployed, Render provides a URL:

```
https://haoracast.onrender.com
```

Your app is now live! 🎉

The main page asks visitors to opt in and choose CPU or WebGPU before running all seven models in their browser. Render fetches/prepares the satellite inputs but does not run the models. The separate single-model PNet++ test remains at `https://haoracast.onrender.com/pnet`.

No new Render environment variables or dashboard changes are required. Keep the existing Earth Engine service-account settings. The existing `bash build.sh` command now exports all seven ONNX models during deployment (about 326 MB total); allow additional build time and storage. Visitors download these model files when they run an analysis, and their device/browser determines inference speed and memory use.

## 📊 Monitoring

### View Logs

1. Go to your service in Render dashboard
2. Click **"Logs"** tab
3. See real-time server logs

### Check Status

- **Dashboard**: Shows service status (Live/Building/Failed)
- **Metrics**: CPU, Memory, Bandwidth usage
- **Events**: Deployment history

## 🔧 Troubleshooting

### Build Fails

**Check build logs** in Render dashboard:

```bash
# Common issues:
# 1. Missing dependencies - Update requirements-render.txt
# 2. Build timeout - Use lighter dependencies
# 3. Python version mismatch - Check runtime.txt
```

### Earth Engine Authentication Fails

Check that the Render Secret File exists at `/etc/secrets/earth-engine-service-account.json`, that `GOOGLE_APPLICATION_CREDENTIALS` points to it, and that `EE_PROJECT` is the project where the Earth Engine API is enabled and the service account is authorized.

### Model Files Too Large

If your `.pth` model files are very large (>100MB):

**Option A: Git LFS**
```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
git commit -m "Add Git LFS tracking"
```

**Option B: External Storage**
- Upload models to Google Cloud Storage / AWS S3
- Download them in `build.sh`:
```bash
# In build.sh
wget https://your-storage-url/model.pth -O checkpoints/model.pth
```

### Out of Memory

Free tier has limited memory. Options:
1. Upgrade to paid tier (512MB → 2GB+)
2. Optimize model loading (load only when needed)
3. Use smaller models or quantization

## 🎨 Custom Domain (Optional)

1. Go to **"Settings"** → **"Custom Domain"**
2. Click **"Add Custom Domain"**
3. Enter your domain: `haoracast.yourdomain.com`
4. Add the CNAME record to your DNS provider:
   ```
   CNAME haoracast → your-app.onrender.com
   ```

## 🔒 Security Best Practices

1. ✅ **Never commit secrets** - Use environment variables
2. ✅ **Use service account** for GEE (not personal credentials)
3. ✅ **Enable HTTPS** (Render provides free SSL)
4. ✅ **Review logs** regularly for suspicious activity
5. ✅ **Keep dependencies updated** - Run `pip list --outdated`

## 📈 Scaling

### Upgrade Plan

For production use, consider upgrading:

| Plan | RAM | CPU | Price | Use Case |
|------|-----|-----|-------|----------|
| Free | 512MB | Shared | $0 | Development/Testing |
| Starter | 2GB | 1 vCPU | $7/mo | Small production |
| Standard | 4GB | 2 vCPU | $25/mo | Production |

### Horizontal Scaling

1. Go to **"Settings"** → **"Scaling"**
2. Increase **"Number of Instances"**
3. Render will load-balance automatically

## 🔄 Update Workflow

```bash
# 1. Make changes locally
# Edit files...

# 2. Test locally
uvicorn service:app --reload --port 8000

# 3. Commit and push
git add .
git commit -m "Describe your changes"
git push origin main

# 4. Render auto-deploys! ✨
# Monitor deployment in Render dashboard
# Check logs for any errors
# Test the live site
```

## 📱 Deployment Notifications

Enable notifications in Render:

1. **Settings** → **"Notifications"**
2. Add email or Slack webhook
3. Get notified on:
   - Successful deployments ✅
   - Failed deployments ❌
   - Service downtime ⚠️

## 🆘 Support

- **Render Docs**: [render.com/docs](https://render.com/docs)
- **Render Community**: [community.render.com](https://community.render.com)
- **HaorCast Issues**: [GitHub Issues](https://github.com/yourusername/HaorCast/issues)

---

**Happy Deploying! 🌊🚀**
