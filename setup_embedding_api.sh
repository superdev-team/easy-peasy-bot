#!/bin/bash
# Complete Embedding API Setup Script
# This script creates all necessary files for the embedding API

echo "================================"
echo "Setting up Embedding API Server"
echo "================================"

# Create the main API file
echo "Creating embedding_api.py..."
cat > embedding_api.py << 'EOF'
#!/usr/bin/env python3
"""
FastAPI Embedding Model Server
Serves embeddings using sentence-transformers on GPU
"""

import os
import time
from typing import List, Dict, Any, Union
import logging
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API requests/responses
class EmbedRequest(BaseModel):
    text: str = Field(..., description="Text to embed", max_length=8192)

class BatchEmbedRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts to embed", max_items=100)

class EmbeddingResponse(BaseModel):
    embedding: List[float] = Field(..., description="Text embedding vector")
    model: str = Field(..., description="Model used for embedding")
    dimensions: int = Field(..., description="Embedding dimensions")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

class BatchEmbeddingResponse(BaseModel):
    embeddings: List[List[float]] = Field(..., description="List of embedding vectors")
    model: str = Field(..., description="Model used for embedding")
    dimensions: int = Field(..., description="Embedding dimensions")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    count: int = Field(..., description="Number of embeddings returned")

class ModelInfo(BaseModel):
    model_name: str
    dimensions: int
    max_seq_length: int
    device: str
    gpu_available: bool
    gpu_memory_gb: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    device: str

# Global model instance
model = None
model_name = "sentence-transformers/all-MiniLM-L6-v2"

# Initialize FastAPI app
app = FastAPI(
    title="Embedding Model API",
    description="High-performance embedding API using sentence-transformers on GPU",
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

def load_model():
    """Load the sentence transformer model onto GPU if available"""
    global model
    try:
        logger.info(f"Loading model: {model_name}")
        
        # Check GPU availability
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        if device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name()}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Load model with GPU support
        model = SentenceTransformer(model_name, device=device)
        
        # Warm up the model with a dummy input
        logger.info("Warming up model...")
        dummy_text = "This is a dummy text for model warmup"
        _ = model.encode([dummy_text])
        
        logger.info("Model loaded and warmed up successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    success = load_model()
    if not success:
        logger.error("Failed to load model during startup")

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        gpu_available=gpu_available,
        device=device
    )

@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    gpu_available = torch.cuda.is_available()
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9 if gpu_available else 0.0
    
    return ModelInfo(
        model_name=model_name,
        dimensions=model.get_sentence_embedding_dimension(),
        max_seq_length=model.max_seq_length,
        device=str(model.device),
        gpu_available=gpu_available,
        gpu_memory_gb=gpu_memory
    )

@app.post("/embed", response_model=EmbeddingResponse)
async def embed_text(request: EmbedRequest):
    """Embed a single text"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        start_time = time.time()
        
        # Generate embedding
        embedding = model.encode([request.text], convert_to_numpy=True)[0]
        
        processing_time = (time.time() - start_time) * 1000
        
        return EmbeddingResponse(
            embedding=embedding.tolist(),
            model=model_name,
            dimensions=len(embedding),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error during embedding: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")

@app.post("/embed/batch", response_model=BatchEmbeddingResponse)
async def embed_batch(request: BatchEmbedRequest):
    """Embed multiple texts in batch"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    try:
        start_time = time.time()
        
        # Generate embeddings in batch (more efficient)
        embeddings = model.encode(request.texts, convert_to_numpy=True)
        
        processing_time = (time.time() - start_time) * 1000
        
        return BatchEmbeddingResponse(
            embeddings=[emb.tolist() for emb in embeddings],
            model=model_name,
            dimensions=len(embeddings[0]),
            processing_time_ms=processing_time,
            count=len(embeddings)
        )
        
    except Exception as e:
        logger.error(f"Error during batch embedding: {e}")
        raise HTTPException(status_code=500, detail=f"Batch embedding failed: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Embedding Model API",
        "model": model_name,
        "endpoints": {
            "health": "/health",
            "model_info": "/model/info", 
            "embed_single": "/embed",
            "embed_batch": "/embed/batch",
            "docs": "/docs"
        },
        "gpu_available": torch.cuda.is_available()
    }

if __name__ == "__main__":
    # Can be run directly for testing
    uvicorn.run(
        "embedding_api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
EOF

# Create requirements file
echo "Creating requirements.txt..."
cat > requirements.txt << 'EOF'
# FastAPI and web server
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.4.2

# ML/AI dependencies
torch>=2.0.0
sentence-transformers>=2.2.0
transformers>=4.30.0
tokenizers>=0.13.0

# Additional dependencies
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.3.0
huggingface_hub>=0.16.0

# Optional: for better performance
accelerate>=0.20.0
EOF

# Create test script
echo "Creating test_api.py for testing..."
cat > test_api.py << 'EOF'
#!/usr/bin/env python3
"""
Test script for the embedding API
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("Testing /health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_model_info():
    """Test model info endpoint"""
    print("\nTesting /model/info endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/model/info")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Model info failed: {e}")
        return False

def test_single_embedding():
    """Test single text embedding"""
    print("\nTesting /embed endpoint...")
    try:
        data = {"text": "This is a test sentence for embedding."}
        response = requests.post(f"{BASE_URL}/embed", json=data)
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"Embedding dimensions: {result.get('dimensions', 'N/A')}")
        print(f"Processing time: {result.get('processing_time_ms', 'N/A'):.2f} ms")
        print(f"First 5 embedding values: {result.get('embedding', [])[:5]}")
        return response.status_code == 200
    except Exception as e:
        print(f"Single embedding test failed: {e}")
        return False

def test_batch_embedding():
    """Test batch text embedding"""
    print("\nTesting /embed/batch endpoint...")
    try:
        data = {
            "texts": [
                "This is the first test sentence.",
                "Here is another sentence for testing.",
                "And a third sentence to complete the batch."
            ]
        }
        response = requests.post(f"{BASE_URL}/embed/batch", json=data)
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"Number of embeddings: {result.get('count', 'N/A')}")
        print(f"Embedding dimensions: {result.get('dimensions', 'N/A')}")
        print(f"Processing time: {result.get('processing_time_ms', 'N/A'):.2f} ms")
        return response.status_code == 200
    except Exception as e:
        print(f"Batch embedding test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("EMBEDDING API TEST SUITE")
    print("=" * 50)
    
    # Wait for server to be ready
    print("Waiting for server to be ready...")
    time.sleep(2)
    
    tests = [
        ("Health Check", test_health),
        ("Model Info", test_model_info),
        ("Single Embedding", test_single_embedding),
        ("Batch Embedding", test_batch_embedding)
    ]
    
    passed = 0
    for test_name, test_func in tests:
        if test_func():
            print(f"✅ {test_name} PASSED")
            passed += 1
        else:
            print(f"❌ {test_name} FAILED")
    
    print(f"\n{passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! API is working correctly.")
    else:
        print("⚠️  Some tests failed. Check the server logs.")

if __name__ == "__main__":
    main()
EOF

# Install dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Make scripts executable
chmod +x embedding_api.py test_api.py

echo "================================"
echo "Setup complete!"
echo "================================"
echo ""
echo "To start the embedding API server:"
echo "  python3 embedding_api.py"
echo ""
echo "Or run in background:"
echo "  nohup python3 embedding_api.py > api.log 2>&1 &"
echo ""
echo "To test the API:"
echo "  python3 test_api.py"
echo ""
echo "API will be available at:"
echo "  - Health: http://localhost:8000/health"
echo "  - Docs: http://localhost:8000/docs"
echo "  - Embed: http://localhost:8000/embed"
echo "  - Batch: http://localhost:8000/embed/batch"
echo ""
echo "External access (replace with actual pod IP):"
echo "  - http://204.52.26.58:8000/docs"
echo "================================"
EOF

chmod +x setup_embedding_api.sh

echo "Setup script created successfully!"
echo ""
echo "INSTRUCTIONS FOR DEPLOYMENT:"
echo "1. Go to your Jupyter notebook: http://204.52.26.58:8888"
echo "2. Open a terminal in Jupyter"
echo "3. Run the following commands:"
echo ""
echo "   # Download and run the setup script"
echo "   curl -o setup_embedding_api.sh 'data:text/plain;base64,$(base64 -w0 setup_embedding_api.sh)' && chmod +x setup_embedding_api.sh && ./setup_embedding_api.sh"
echo ""
echo "Or alternatively, copy the script content manually into the Jupyter terminal."