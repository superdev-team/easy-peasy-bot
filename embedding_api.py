#!/usr/bin/env python3
"""
Embedding Model API Server
Deploys BAAI/bge-large-en-v1.5 embedding model as REST API
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import torch
from sentence_transformers import SentenceTransformer
import uvicorn
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Embedding Model API",
    description="High-quality text embeddings using BAAI/bge-large-en-v1.5",
    version="1.0.0"
)

# Global model variable
model = None
device = None

class EmbedRequest(BaseModel):
    """Request model for embedding generation"""
    texts: List[str]
    normalize: bool = True
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": ["Hello world", "How are you?"],
                "normalize": True
            }
        }

class EmbedResponse(BaseModel):
    """Response model for embedding generation"""
    embeddings: List[List[float]]
    model: str
    dimension: int
    num_texts: int
    processing_time_ms: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    device: str
    model_name: str

@app.on_event("startup")
async def load_model():
    """Load the embedding model on startup"""
    global model, device
    
    try:
        logger.info("Starting model loading...")
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        if device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        # Load model
        model_name = "BAAI/bge-large-en-v1.5"
        logger.info(f"Loading model: {model_name}")
        
        model = SentenceTransformer(model_name, device=device)
        
        # Warm up with a test embedding
        logger.info("Warming up model...")
        _ = model.encode(["warmup"], normalize_embeddings=True)
        
        logger.info("Model loaded successfully!")
        logger.info(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Embedding Model API",
        "model": "BAAI/bge-large-en-v1.5",
        "endpoints": {
            "health": "/health",
            "embed": "/embed",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=str(device),
        model_name="BAAI/bge-large-en-v1.5"
    )

@app.post("/embed", response_model=EmbedResponse)
async def generate_embeddings(request: EmbedRequest):
    """
    Generate embeddings for input texts
    
    Args:
        request: EmbedRequest containing texts and normalization flag
        
    Returns:
        EmbedResponse with embeddings and metadata
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per request")
    
    try:
        start_time = datetime.now()
        
        logger.info(f"Processing {len(request.texts)} texts...")
        
        # Generate embeddings
        embeddings = model.encode(
            request.texts,
            normalize_embeddings=request.normalize,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Convert to list format
        embeddings_list = embeddings.tolist()
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds() * 1000
        
        logger.info(f"Generated embeddings in {processing_time:.2f}ms")
        
        return EmbedResponse(
            embeddings=embeddings_list,
            model="BAAI/bge-large-en-v1.5",
            dimension=len(embeddings_list[0]),
            num_texts=len(embeddings_list),
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")

@app.get("/model-info")
async def model_info():
    """Get detailed model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_name": "BAAI/bge-large-en-v1.5",
        "embedding_dimension": model.get_sentence_embedding_dimension(),
        "max_sequence_length": model.max_seq_length,
        "device": str(device),
        "model_type": "SentenceTransformer",
        "normalize_embeddings": True
    }
    
    if device == "cuda":
        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            "gpu_memory_cached_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 2)
        })
    
    return info

if __name__ == "__main__":
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8888,
        log_level="info"
    )
