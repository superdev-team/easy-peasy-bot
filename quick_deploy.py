#!/usr/bin/env python3
"""
Quick Deploy - Single File Embedding Server
Run this on your GPU pod to instantly deploy an embedding model API.

Usage:
    python3 quick_deploy.py

This will:
1. Install all required dependencies
2. Download and load the embedding model
3. Start the FastAPI server on port 8000
"""

import subprocess
import sys
import os
import time

def install_requirements():
    """Install all required packages"""
    print("🔧 Installing requirements...")
    requirements = [
        "fastapi==0.104.1",
        "uvicorn[standard]==0.24.0", 
        "sentence-transformers==2.2.2",
        "torch>=2.0.0",
        "transformers>=4.21.0",
        "numpy>=1.21.0",
        "psutil>=5.9.0",
        "pydantic>=2.0.0",
        "python-multipart>=0.0.6"
    ]
    
    for req in requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", req])
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {req}: {e}")
            return False
    
    print("✅ All requirements installed successfully!")
    return True

def create_embedding_server():
    """Create the embedding server code"""
    server_code = '''#!/usr/bin/env python3
"""
FastAPI Embedding Model Server - GPU Optimized
"""

import os
import logging
import time
from typing import List, Union, Dict, Any, Optional
from datetime import datetime
import torch
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from sentence_transformers import SentenceTransformer
import psutil
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EmbeddingRequest(BaseModel):
    texts: Union[str, List[str]] = Field(..., description="Text(s) to embed")
    normalize: bool = Field(True, description="Normalize embeddings to unit length")
    
    @validator('texts')
    def validate_texts(cls, v):
        if isinstance(v, str):
            return [v] if v.strip() else None
        elif isinstance(v, list):
            if len(v) == 0 or len(v) > 100:
                raise ValueError("Provide 1-100 texts")
            return [t for t in v if isinstance(t, str) and t.strip()]
        raise ValueError("texts must be string or list of strings")

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model_name: str
    embedding_dim: int
    processing_time: float
    text_count: int

class ModelInfoResponse(BaseModel):
    model_name: str
    max_seq_length: int
    embedding_dim: int
    device: str
    gpu_memory_gb: Optional[float] = None

# Global model instance
model = None
model_name = "all-MiniLM-L6-v2"  # Fast, efficient model

def load_model():
    global model
    logger.info(f"Loading model: {model_name}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info(f"GPU: {gpu_name}, Memory: {gpu_memory:.1f}GB")
    
    model = SentenceTransformer(model_name, device=device)
    logger.info(f"Model loaded on {device}")

# FastAPI app
app = FastAPI(
    title="🚀 GPU Embedding API",
    description="High-performance embedding API running on A100",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
async def startup():
    load_model()

@app.get("/")
async def root():
    return {"message": "🤖 Embedding API Ready", "docs": "/docs"}

@app.get("/health")
async def health():
    gpu_memory_gb = None
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "gpu_available": torch.cuda.is_available(),
        "gpu_memory_gb": gpu_memory_gb,
        "cpu_percent": psutil.cpu_percent()
    }

@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if not model:
        raise HTTPException(500, "Model not loaded")
    
    gpu_memory_gb = None
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    
    return ModelInfoResponse(
        model_name=model_name,
        max_seq_length=model.max_seq_length,
        embedding_dim=model.get_sentence_embedding_dimension(),
        device=str(model.device),
        gpu_memory_gb=gpu_memory_gb
    )

@app.post("/embed", response_model=EmbeddingResponse)
async def embed(request: EmbeddingRequest):
    if not model:
        raise HTTPException(500, "Model not loaded")
    
    start_time = time.time()
    
    try:
        embeddings = model.encode(
            request.texts,
            convert_to_numpy=True,
            normalize_embeddings=request.normalize,
            show_progress_bar=False
        )
        
        if len(request.texts) == 1:
            embeddings = [embeddings.tolist()]
        else:
            embeddings = embeddings.tolist()
        
        processing_time = time.time() - start_time
        
        return EmbeddingResponse(
            embeddings=embeddings,
            model_name=model_name,
            embedding_dim=len(embeddings[0]),
            processing_time=processing_time,
            text_count=len(request.texts)
        )
    except Exception as e:
        raise HTTPException(500, f"Embedding failed: {str(e)}")

if __name__ == "__main__":
    print("🚀 Starting Embedding Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
'''
    
    with open("embedding_server.py", "w") as f:
        f.write(server_code)
    
    print("✅ Embedding server code created!")

def main():
    print("🚀 Quick Deploy - Embedding Server")
    print("=" * 50)
    
    # Check GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU Available: {gpu_name}")
        else:
            print("⚠️  No GPU detected - will use CPU")
    except ImportError:
        print("ℹ️  PyTorch not installed yet")
    
    print()
    
    # Install requirements
    if not install_requirements():
        print("❌ Failed to install requirements")
        return
    
    print()
    
    # Create server
    create_embedding_server()
    
    print()
    print("🎉 Deployment Complete!")
    print("=" * 50)
    print("🚀 Starting server...")
    print()
    print("📡 Server will be available at:")
    print("   • API: http://0.0.0.0:8000")
    print("   • Docs: http://0.0.0.0:8000/docs")
    print()
    print("🔗 From outside the pod, use:")
    print("   • API: http://204.52.26.58:8000")
    print("   • Docs: http://204.52.26.58:8000/docs")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 50)
    
    # Start server
    try:
        os.system("python3 embedding_server.py")
    except KeyboardInterrupt:
        print("\n👋 Server stopped.")

if __name__ == "__main__":
    main()