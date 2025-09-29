#!/usr/bin/env python3
"""
FastAPI Embedding Model Server
Provides REST API endpoints for generating text embeddings using sentence-transformers
"""

import os
import logging
import time
from typing import List, Union, Dict, Any, Optional
from datetime import datetime
import asyncio
import uvicorn
import torch
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from sentence_transformers import SentenceTransformer
import psutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('embedding_server.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Pydantic models for request/response validation
class EmbeddingRequest(BaseModel):
    texts: Union[str, List[str]] = Field(..., description="Single text or list of texts to embed")
    normalize: bool = Field(True, description="Whether to normalize embeddings to unit length")
    
    @validator('texts')
    def validate_texts(cls, v):
        if isinstance(v, str):
            if len(v.strip()) == 0:
                raise ValueError("Text cannot be empty")
            return [v]
        elif isinstance(v, list):
            if len(v) == 0:
                raise ValueError("Text list cannot be empty")
            if len(v) > 100:  # Batch size limit
                raise ValueError("Maximum batch size is 100 texts")
            for text in v:
                if not isinstance(text, str) or len(text.strip()) == 0:
                    raise ValueError("All texts must be non-empty strings")
            return v
        else:
            raise ValueError("texts must be a string or list of strings")

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]] = Field(..., description="List of embedding vectors")
    model_name: str = Field(..., description="Name of the embedding model used")
    embedding_dim: int = Field(..., description="Dimension of embedding vectors")
    processing_time: float = Field(..., description="Processing time in seconds")
    text_count: int = Field(..., description="Number of texts processed")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Health status")
    model_loaded: bool = Field(..., description="Whether embedding model is loaded")
    gpu_available: bool = Field(..., description="Whether GPU is available")
    gpu_memory_used: Optional[float] = Field(None, description="GPU memory usage percentage")
    cpu_usage: float = Field(..., description="CPU usage percentage")
    memory_usage: float = Field(..., description="RAM usage percentage")
    uptime: str = Field(..., description="Server uptime")

class ModelInfoResponse(BaseModel):
    model_name: str = Field(..., description="Name of the embedding model")
    max_seq_length: int = Field(..., description="Maximum sequence length")
    embedding_dim: int = Field(..., description="Embedding dimension")
    device: str = Field(..., description="Device model is running on")
    model_size_mb: Optional[float] = Field(None, description="Model size in MB")

class EmbeddingServer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.device = None
        self.start_time = datetime.now()
        self.embedding_cache = {}  # Simple in-memory cache
        self.max_cache_size = 1000
        
    def load_model(self):
        """Load the sentence transformer model"""
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Check GPU availability
            if torch.cuda.is_available():
                self.device = "cuda"
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"GPU available: {gpu_name} (Count: {gpu_count})")
            else:
                self.device = "cpu"
                logger.warning("GPU not available, using CPU")
            
            # Load model
            self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded successfully on {self.device}")
            
            # Get model info
            max_seq_length = self.model.max_seq_length
            embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model info - Max seq length: {max_seq_length}, Embedding dim: {embedding_dim}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise RuntimeError(f"Failed to load model: {str(e)}")
    
    def get_embeddings(self, texts: List[str], normalize: bool = True) -> tuple:
        """Generate embeddings for input texts"""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        try:
            # Check cache first (for single texts)
            cached_embeddings = []
            uncached_texts = []
            uncached_indices = []
            
            if len(texts) == 1 and texts[0] in self.embedding_cache:
                cached_embeddings = [self.embedding_cache[texts[0]]]
                logger.info("Using cached embedding")
            else:
                # Generate embeddings
                logger.info(f"Generating embeddings for {len(texts)} texts")
                
                # Use sentence-transformers encode method
                embeddings = self.model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=normalize,
                    show_progress_bar=len(texts) > 10
                )
                
                # Convert to list format
                if len(texts) == 1:
                    embeddings = [embeddings.tolist()]
                else:
                    embeddings = embeddings.tolist()
                
                # Cache single text embeddings
                if len(texts) == 1 and len(self.embedding_cache) < self.max_cache_size:
                    self.embedding_cache[texts[0]] = embeddings[0]
                
                cached_embeddings = embeddings
            
            processing_time = time.time() - start_time
            logger.info(f"Generated {len(cached_embeddings)} embeddings in {processing_time:.3f}s")
            
            return cached_embeddings, processing_time
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise RuntimeError(f"Failed to generate embeddings: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            max_seq_length = self.model.max_seq_length
            embedding_dim = self.model.get_sentence_embedding_dimension()
            
            # Estimate model size (rough approximation)
            model_size_mb = None
            try:
                param_count = sum(p.numel() for p in self.model.parameters())
                model_size_mb = (param_count * 4) / (1024 * 1024)  # Assuming float32
            except:
                pass
            
            return {
                "model_name": self.model_name,
                "max_seq_length": max_seq_length,
                "embedding_dim": embedding_dim,
                "device": str(self.device),
                "model_size_mb": model_size_mb
            }
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            raise RuntimeError(f"Failed to get model info: {str(e)}")

# Initialize embedding server
embedding_server = EmbeddingServer()

# Create FastAPI app
app = FastAPI(
    title="Embedding Model API",
    description="High-performance REST API for generating text embeddings using sentence-transformers",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure as needed for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting embedding server...")
    try:
        embedding_server.load_model()
        logger.info("Embedding server started successfully")
    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}")
        raise

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with basic information"""
    return {
        "message": "Embedding Model API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        # Calculate uptime
        uptime = datetime.now() - embedding_server.start_time
        uptime_str = str(uptime).split('.')[0]  # Remove microseconds
        
        # Get system metrics
        cpu_usage = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        memory_usage = memory.percent
        
        # Get GPU info if available
        gpu_available = torch.cuda.is_available()
        gpu_memory_used = None
        if gpu_available:
            try:
                gpu_memory_used = (torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()) * 100
            except:
                pass
        
        return HealthResponse(
            status="healthy",
            model_loaded=embedding_server.model is not None,
            gpu_available=gpu_available,
            gpu_memory_used=gpu_memory_used,
            cpu_usage=cpu_usage,
            memory_usage=memory_usage,
            uptime=uptime_str
        )
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Health check failed: {str(e)}"
        )

@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get information about the loaded model"""
    try:
        model_info = embedding_server.get_model_info()
        return ModelInfoResponse(**model_info)
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )

@app.post("/embed", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """Generate embeddings for input texts"""
    try:
        logger.info(f"Embedding request for {len(request.texts)} texts")
        
        # Generate embeddings
        embeddings, processing_time = embedding_server.get_embeddings(
            request.texts, 
            normalize=request.normalize
        )
        
        return EmbeddingResponse(
            embeddings=embeddings,
            model_name=embedding_server.model_name,
            embedding_dim=len(embeddings[0]) if embeddings else 0,
            processing_time=processing_time,
            text_count=len(request.texts)
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Embedding error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate embeddings: {str(e)}"
        )

@app.post("/embed/batch", response_model=EmbeddingResponse)
async def create_batch_embeddings(request: EmbeddingRequest):
    """Alias for batch embedding processing (same as /embed)"""
    return await create_embeddings(request)

@app.get("/models/available")
async def get_available_models():
    """Get list of available embedding models"""
    return {
        "available_models": [
            {
                "name": "all-MiniLM-L6-v2",
                "description": "Lightweight, fast, good performance",
                "dimensions": 384
            },
            {
                "name": "all-mpnet-base-v2", 
                "description": "Higher quality, slower",
                "dimensions": 768
            },
            {
                "name": "all-distilroberta-v1",
                "description": "Good balance of speed and quality",
                "dimensions": 768
            },
            {
                "name": "paraphrase-multilingual-MiniLM-L12-v2",
                "description": "Multilingual support",
                "dimensions": 384
            }
        ],
        "current_model": embedding_server.model_name
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status_code": 500}
    )

if __name__ == "__main__":
    # Configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    MODEL_NAME = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
    
    # Update model name if specified
    embedding_server.model_name = MODEL_NAME
    
    logger.info(f"Starting server on {HOST}:{PORT} with model {MODEL_NAME}")
    
    # Run server
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        access_log=True
    )