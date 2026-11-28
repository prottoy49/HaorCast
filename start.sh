#!/usr/bin/env bash
# Render.com start script

set -o errexit

echo "🌊 Starting HaorCast server..."

# Run the FastAPI application
exec uvicorn service:app --host 0.0.0.0 --port $PORT
