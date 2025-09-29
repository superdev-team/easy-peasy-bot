#!/usr/bin/env python3

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Union
import torch
import numpy as np
import logging
import sys
from sentence_transformers import SentenceTransformer
import uvicorn

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Simple Embedding API",
    description="A simple embedding service running on A100 GPU with CrusoeCloud",
    version="1.0.0"
)

# Global model variable
model = None

class EmbeddingRequest(BaseModel):
    text: Union[str, List[str]]
    normalize: Optional[bool] = True

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimensions: int

class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    model_loaded: bool
    device: str

def load_model():
    """Load the embedding model on GPU if available"""
    global model
    
    try:
        # Check GPU availability
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU available: {gpu_name}")
        else:
            device = "cpu"
            logger.warning("GPU not available, using CPU")
        
        # Load a popular embedding model
        model_name = "all-MiniLM-L6-v2"  # Fast and efficient model
        logger.info(f"Loading model: {model_name}")
        
        model = SentenceTransformer(model_name, device=device)
        
        logger.info(f"Model loaded successfully on {device}")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting embedding service...")
    success = load_model()
    if not success:
        logger.error("Failed to load model on startup")
        sys.exit(1)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with basic info"""
    return {
        "message": "Simple Embedding API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "embed": "/embed",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global model
    
    gpu_available = torch.cuda.is_available()
    model_loaded = model is not None
    device = "cuda" if gpu_available else "cpu"
    
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        gpu_available=gpu_available,
        model_loaded=model_loaded,
        device=device
    )

@app.post("/embed", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """Create embeddings for input text"""
    global model
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Handle both single string and list of strings
        texts = request.text if isinstance(request.text, list) else [request.text]
        
        # Generate embeddings
        embeddings = model.encode(
            texts,
            normalize_embeddings=request.normalize,
            convert_to_tensor=False,
            show_progress_bar=False
        )
        
        # Ensure embeddings are in the right format
        if len(texts) == 1 and not isinstance(request.text, list):
            embeddings = [embeddings.tolist()] if hasattr(embeddings, 'tolist') else [embeddings]
        else:
            embeddings = embeddings.tolist() if hasattr(embeddings, 'tolist') else embeddings
        
        return EmbeddingResponse(
            embeddings=embeddings,
            model="all-MiniLM-L6-v2",
            dimensions=len(embeddings[0])
        )
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")

@app.get("/gpu-info")
async def gpu_info():
    """Get GPU information"""
    if not torch.cuda.is_available():
        return {"gpu_available": False, "message": "No GPU available"}
    
    return {
        "gpu_available": True,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB",
        "cuda_version": torch.version.cuda
    }

if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )