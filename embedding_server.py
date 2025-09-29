from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from typing import List, Union
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Embedding Model API",
    description="High-performance embedding model API running on A100 GPU",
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

# Request/Response models
class EmbedRequest(BaseModel):
    text: Union[str, List[str]] = Field(..., description="Single text or list of texts to embed")
    normalize: bool = Field(default=True, description="Whether to normalize embeddings to unit length")

class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimension: int
    processing_time: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model_name: str

# Global model variable
model = None
model_name = None
device = None

@app.on_event("startup")
async def load_model():
    """Load the embedding model on startup"""
    global model, model_name, device
    
    try:
        # Check GPU availability
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        if device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Load a high-quality embedding model
        # Options: 
        # - "all-MiniLM-L6-v2" (384 dim, fast, good quality)
        # - "all-mpnet-base-v2" (768 dim, slower, better quality)
        # - "BAAI/bge-large-en-v1.5" (1024 dim, state-of-the-art)
        model_name = "BAAI/bge-large-en-v1.5"  # Using SOTA model for A100
        
        logger.info(f"Loading model: {model_name}")
        model = SentenceTransformer(model_name, device=device)
        logger.info(f"Model loaded successfully on {device}")
        logger.info(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Embedding Model API",
        "model": model_name,
        "dimension": model.get_sentence_embedding_dimension() if model else None,
        "endpoints": {
            "/embed": "POST - Generate embeddings",
            "/health": "GET - Check API health",
            "/docs": "GET - API documentation"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        device=str(device),
        model_name=model_name or "not_loaded"
    )

@app.post("/embed", response_model=EmbedResponse)
async def embed_text(request: EmbedRequest):
    """
    Generate embeddings for input text(s)
    
    Args:
        request: EmbedRequest containing text(s) and normalization flag
    
    Returns:
        EmbedResponse with embeddings and metadata
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        start_time = time.time()
        
        # Handle single string or list of strings
        texts = [request.text] if isinstance(request.text, str) else request.text
        
        if not texts or len(texts) == 0:
            raise HTTPException(status_code=400, detail="No text provided")
        
        # Generate embeddings
        embeddings = model.encode(
            texts,
            normalize_embeddings=request.normalize,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        # Convert to list format for JSON response
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
        
        embeddings_list = embeddings.tolist()
        processing_time = time.time() - start_time
        
        logger.info(f"Processed {len(texts)} text(s) in {processing_time:.3f}s")
        
        return EmbedResponse(
            embeddings=embeddings_list,
            model=model_name,
            dimension=len(embeddings_list[0]),
            processing_time=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating embeddings: {str(e)}")

@app.post("/similarity")
async def compute_similarity(text1: str, text2: str):
    """
    Compute cosine similarity between two texts
    
    Args:
        text1: First text
        text2: Second text
    
    Returns:
        Similarity score between -1 and 1
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        embeddings = model.encode([text1, text2], normalize_embeddings=True, convert_to_numpy=True)
        similarity = np.dot(embeddings[0], embeddings[1])
        
        return {
            "text1": text1,
            "text2": text2,
            "similarity": float(similarity),
            "model": model_name
        }
    except Exception as e:
        logger.error(f"Error computing similarity: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
