#!/bin/bash

# A100 Embedding Server Deployment Script
# Run this on your A100 pod to set up the embedding server

set -e

echo "🚀 Setting up A100 Embedding Server..."

# Check if we're on GPU
if command -v nvidia-smi &> /dev/null; then
    echo "✅ GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠️  No GPU detected - server will run on CPU"
fi

# Update system
echo "📦 Updating system packages..."
apt-get update -q
apt-get install -y python3-pip python3-venv wget curl

# Create project directory
PROJECT_DIR="/root/embedding-server"
mkdir -p $PROJECT_DIR
cd $PROJECT_DIR

echo "📁 Working in: $PROJECT_DIR"

# Create virtual environment
echo "🐍 Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with CUDA support first
echo "🔥 Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
echo "📚 Installing Python dependencies..."
cat > requirements.txt << 'EOF'
fastapi==0.104.1
uvicorn[standard]==0.24.0
sentence-transformers==2.2.2
transformers>=4.21.0
numpy>=1.21.0
pydantic>=2.0.0
python-multipart==0.0.6
scipy>=1.9.0
scikit-learn>=1.2.0
huggingface-hub>=0.16.4
EOF

pip install -r requirements.txt

# Create the embedding server
echo "🤖 Creating embedding server..."
cat > embedding_server.py << 'EOF'
#!/usr/bin/env python3
"""
High-Performance Embedding Server
Runs on A100 GPU with FastAPI
"""

import os
import time
import logging
from typing import List, Dict, Any
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models
class EmbeddingRequest(BaseModel):
    texts: List[str]
    normalize: bool = True

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimensions: int
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    gpu_available: bool
    model_name: str

# Global model instance
model = None
model_name = "sentence-transformers/all-mpnet-base-v2"  # High-quality 768-dim embeddings
device = None

def load_model():
    """Load the embedding model on GPU if available"""
    global model, device
    
    # Check GPU availability
    if torch.cuda.is_available():
        device = "cuda"
        logger.info(f"CUDA available. Using GPU: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = "cpu"
        logger.warning("CUDA not available. Using CPU.")
    
    logger.info(f"Loading model: {model_name} on {device}")
    start_time = time.time()
    
    try:
        model = SentenceTransformer(model_name, device=device)
        load_time = time.time() - start_time
        logger.info(f"Model loaded successfully in {load_time:.2f}s")
        
        # Test model with a sample
        test_embedding = model.encode("Hello world", convert_to_tensor=False)
        logger.info(f"Model test successful. Embedding dim: {len(test_embedding)}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

# Initialize FastAPI app
app = FastAPI(
    title="A100 Embedding Server",
    description="High-performance embedding server running on A100 GPU",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=device or "unknown",
        gpu_available=torch.cuda.is_available(),
        model_name=model_name
    )

@app.post("/embed", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """Generate embeddings for input texts"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Too many texts (max 100 per request)")
    
    try:
        start_time = time.time()
        
        # Generate embeddings
        logger.info(f"Processing {len(request.texts)} texts")
        embeddings = model.encode(
            request.texts,
            convert_to_tensor=False,
            normalize_embeddings=request.normalize,
            show_progress_bar=len(request.texts) > 10
        )
        
        processing_time = time.time() - start_time
        
        # Convert to list format
        if len(embeddings.shape) == 1:
            embeddings = [embeddings.tolist()]
        else:
            embeddings = embeddings.tolist()
        
        logger.info(f"Generated {len(embeddings)} embeddings in {processing_time:.3f}s")
        
        return EmbeddingResponse(
            embeddings=embeddings,
            model=model_name,
            dimensions=len(embeddings[0]),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with basic info"""
    return {
        "service": "A100 Embedding Server",
        "model": model_name,
        "device": device,
        "endpoints": {
            "health": "/health",
            "embed": "/embed",
            "docs": "/docs"
        },
        "example_usage": {
            "curl": """curl -X POST "http://your-pod-ip:8000/embed" \\
     -H "Content-Type: application/json" \\
     -d '{"texts": ["Hello world", "How are you?"]}'"""
        }
    }

@app.get("/benchmark")
async def benchmark():
    """Simple benchmark endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    test_texts = [
        "This is a test sentence for benchmarking.",
        "Machine learning is transforming technology.",
        "Natural language processing enables AI to understand text.",
        "GPU acceleration makes deep learning faster.",
        "Embeddings capture semantic meaning in vector space."
    ] * 10  # 50 texts total
    
    start_time = time.time()
    embeddings = model.encode(test_texts, convert_to_tensor=False)
    processing_time = time.time() - start_time
    
    throughput = len(test_texts) / processing_time
    
    return {
        "texts_processed": len(test_texts),
        "processing_time": f"{processing_time:.3f}s",
        "throughput": f"{throughput:.1f} texts/second",
        "embedding_dimensions": len(embeddings[0]),
        "device": device,
        "model": model_name
    }

if __name__ == "__main__":
    # For direct execution
    print(f"Starting embedding server with model: {model_name}")
    print(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    uvicorn.run(
        "embedding_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
EOF

# Make the server executable
chmod +x embedding_server.py

# Create a systemd service for auto-restart
echo "⚙️ Creating systemd service..."
cat > /etc/systemd/system/embedding-server.service << EOF
[Unit]
Description=A100 Embedding Server
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=$PROJECT_DIR
Environment=PATH=$PROJECT_DIR/venv/bin
ExecStart=$PROJECT_DIR/venv/bin/python $PROJECT_DIR/embedding_server.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Enable and start the service
systemctl daemon-reload
systemctl enable embedding-server

# Create startup script
echo "📋 Creating startup script..."
cat > start_server.sh << 'EOF'
#!/bin/bash
cd /root/embedding-server
source venv/bin/activate

echo "🚀 Starting A100 Embedding Server..."
echo "📍 Server will be available at: http://$(curl -s ifconfig.me):8000"
echo "📚 API docs will be at: http://$(curl -s ifconfig.me):8000/docs"
echo ""
echo "🔍 Checking GPU status..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
else
    echo "No GPU detected"
fi
echo ""

python embedding_server.py
EOF

chmod +x start_server.sh

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 To start the server manually:"
echo "   cd $PROJECT_DIR && ./start_server.sh"
echo ""
echo "🔧 To start as system service:"
echo "   systemctl start embedding-server"
echo "   systemctl status embedding-server"
echo ""
echo "📍 Server will be available at: http://$(curl -s ifconfig.me 2>/dev/null || echo 'YOUR_POD_IP'):8000"
echo "📚 API documentation at: http://$(curl -s ifconfig.me 2>/dev/null || echo 'YOUR_POD_IP'):8000/docs"
echo ""
echo "🧪 Test the server:"
echo '   curl -X POST "http://YOUR_POD_IP:8000/embed" \'
echo '        -H "Content-Type: application/json" \'
echo '        -d '"'"'{"texts": ["Hello world", "How are you?"]}'"'"
echo ""