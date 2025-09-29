#!/bin/bash

echo "=========================================="
echo "Embedding Model Deployment Script"
echo "=========================================="

# Install dependencies
echo ""
echo "[1/4] Installing Python dependencies..."
pip install -q fastapi==0.109.0 uvicorn[standard]==0.27.0 sentence-transformers==2.3.1 torch>=2.0.0 numpy>=1.24.0 pydantic>=2.0.0

# Check GPU availability
echo ""
echo "[2/4] Checking GPU availability..."
python3 << EOF
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
EOF

# Start the server in the background
echo ""
echo "[3/4] Starting embedding server on port 8000..."
nohup python3 embedding_server.py > embedding_server.log 2>&1 &
SERVER_PID=$!
echo "Server started with PID: $SERVER_PID"
echo $SERVER_PID > server.pid

# Wait for server to be ready
echo ""
echo "[4/4] Waiting for server to be ready..."
sleep 10

# Check if server is running
if ps -p $SERVER_PID > /dev/null; then
    echo ""
    echo "=========================================="
    echo "✓ Deployment successful!"
    echo "=========================================="
    echo ""
    echo "Server is running on port 8000"
    echo "Log file: embedding_server.log"
    echo "PID file: server.pid"
    echo ""
    echo "API Endpoints:"
    echo "  - Health Check: http://$(curl -s ifconfig.me):8000/health"
    echo "  - Embed Text: POST http://$(curl -s ifconfig.me):8000/embed"
    echo "  - API Docs: http://$(curl -s ifconfig.me):8000/docs"
    echo ""
    echo "To stop the server: kill \$(cat server.pid)"
    echo "To view logs: tail -f embedding_server.log"
    echo ""
else
    echo ""
    echo "✗ Server failed to start. Check embedding_server.log for errors."
    exit 1
fi
