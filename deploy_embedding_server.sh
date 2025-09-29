#!/bin/bash

# Embedding Server Deployment Script
set -e

echo "🚀 Starting Embedding Server Deployment..."

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if running on GPU
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✓ NVIDIA GPU detected${NC}"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
else
    echo -e "${YELLOW}⚠ No NVIDIA GPU detected, will use CPU${NC}"
fi

# Install dependencies
echo -e "${YELLOW}📦 Installing dependencies...${NC}"
pip install --upgrade pip
pip install -r requirements.txt

# Check PyTorch GPU support
echo -e "${YELLOW}🔍 Checking PyTorch GPU support...${NC}"
python3 -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}') if torch.cuda.is_available() else None"

# Set default model if not specified
MODEL_NAME=${MODEL_NAME:-"all-MiniLM-L6-v2"}
PORT=${PORT:-8000}

echo -e "${GREEN}🤖 Starting embedding server with model: ${MODEL_NAME}${NC}"
echo -e "${GREEN}🌐 Server will be available at: http://0.0.0.0:${PORT}${NC}"
echo -e "${GREEN}📚 API Documentation: http://0.0.0.0:${PORT}/docs${NC}"

# Start the server
export MODEL_NAME=${MODEL_NAME}
export PORT=${PORT}
export HOST="0.0.0.0"

python3 embedding_server.py