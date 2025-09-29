#!/bin/bash
# Embedding API Server Startup Script

echo "Starting Embedding Model API Server..."
echo "================================================"

# Check if running on GPU
python3 -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
if python3 -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo "GPU detected! Starting server with GPU acceleration..."
    python3 -c "import torch; print(f'GPU: {torch.cuda.get_device_name()}')"
else
    echo "No GPU detected. Starting server with CPU..."
fi

echo "================================================"
echo "Server will be available at:"
echo "  - Local: http://localhost:8000"
echo "  - External: http://0.0.0.0:8000"
echo "  - API Docs: http://localhost:8000/docs"
echo "  - Health Check: http://localhost:8000/health"
echo "================================================"

# Start the server
python3 embedding_api.py