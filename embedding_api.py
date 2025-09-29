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