#!/bin/bash

echo "🚀 Setting up Simple Embedding API on A100 GPU"
echo "==============================================="

# Check if running on GPU
echo "🔍 Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo "⚠️  No NVIDIA GPU detected"
fi

# Update package list
echo "📦 Updating system packages..."
sudo apt-get update -y

# Install Python pip if not already installed
echo "🐍 Installing Python dependencies..."
sudo apt-get install -y python3-pip

# Upgrade pip
python3 -m pip install --upgrade pip

# Install PyTorch with CUDA support first
echo "🔥 Installing PyTorch with CUDA support..."
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
echo "📚 Installing other dependencies..."
pip3 install -r requirements.txt

# Verify GPU access in Python
echo "🧪 Testing GPU access in Python..."
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('Running on CPU')
"

# Make scripts executable
chmod +x test_embedding_api.py

echo "🌟 Setup complete! Starting embedding server..."
echo "================================================"

# Start the server
echo "🚀 Starting FastAPI server on port 8000..."
python3 embedding_server.py &

# Wait a few seconds for the server to start
sleep 10

# Run tests
echo "🧪 Running API tests..."
python3 test_embedding_api.py

echo "✅ Setup and testing complete!"
echo "📡 API is running at http://0.0.0.0:8000"
echo "📖 API documentation available at http://0.0.0.0:8000/docs"
echo ""
echo "🌐 To test from outside the pod, use the pod's external IP and port 8000"
echo "💡 You can test the API with:"
echo "   curl -X POST 'http://localhost:8000/embed' -H 'Content-Type: application/json' -d '{\"text\": \"Hello world!\"}'"