# Embedding Model API - Deployment Guide

## Overview
This deployment package sets up a high-performance embedding model API on your A100 GPU using the state-of-the-art **BAAI/bge-large-en-v1.5** model.

**Model Specifications:**
- **Model**: BAAI/bge-large-en-v1.5 (1024 dimensions)
- **Quality**: State-of-the-art English embedding model
- **Speed**: Optimized for GPU inference
- **Use Cases**: Semantic search, text similarity, clustering, classification

## Quick Start

### Step 1: Connect to Your Pod
```bash
ssh root@204.52.26.58 -p 1234
```

### Step 2: Transfer Files
From your local machine, run:
```bash
# Create a directory for the files
mkdir -p embedding_api
cd embedding_api

# Copy all files (embedding_server.py, requirements.txt, test_embedding_api.py, deploy.sh)
```

Or manually create the files on the pod using the content provided.

### Step 3: Deploy
```bash
chmod +x deploy.sh
./deploy.sh
```

The deployment script will:
1. Install all Python dependencies
2. Verify GPU availability
3. Start the embedding server on port 8000
4. Display connection information

## Manual Deployment

If you prefer manual setup:

```bash
# Install dependencies
pip install fastapi uvicorn sentence-transformers torch numpy pydantic

# Start server
python3 embedding_server.py
```

For background execution:
```bash
nohup python3 embedding_server.py > embedding_server.log 2>&1 &
echo $! > server.pid
```

## API Endpoints

### 1. Health Check
```bash
curl http://204.52.26.58:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "model_name": "BAAI/bge-large-en-v1.5"
}
```

### 2. Generate Embeddings - Single Text
```bash
curl -X POST http://204.52.26.58:8000/embed \
  -H "Content-Type: application/json" \
  -d '{
    "text": "What is the capital of France?",
    "normalize": true
  }'
```

**Response:**
```json
{
  "embeddings": [[0.123, -0.456, 0.789, ...]],
  "model": "BAAI/bge-large-en-v1.5",
  "dimension": 1024,
  "processing_time": 0.0234
}
```

### 3. Generate Embeddings - Batch
```bash
curl -X POST http://204.52.26.58:8000/embed \
  -H "Content-Type: application/json" \
  -d '{
    "text": [
      "The cat sits on the mat",
      "A dog plays in the park",
      "Machine learning is fascinating"
    ],
    "normalize": true
  }'
```

**Response:**
```json
{
  "embeddings": [
    [0.123, -0.456, ...],
    [0.234, -0.567, ...],
    [0.345, -0.678, ...]
  ],
  "model": "BAAI/bge-large-en-v1.5",
  "dimension": 1024,
  "processing_time": 0.0456
}
```

### 4. Compute Similarity
```bash
curl -X POST "http://204.52.26.58:8000/similarity?text1=The%20cat%20sits&text2=A%20cat%20is%20sitting" 
```

**Response:**
```json
{
  "text1": "The cat sits",
  "text2": "A cat is sitting",
  "similarity": 0.8734,
  "model": "BAAI/bge-large-en-v1.5"
}
```

### 5. API Documentation
Visit: http://204.52.26.58:8000/docs

Interactive Swagger UI with all endpoints and examples.

## Testing

Run the test suite:
```bash
python3 test_embedding_api.py
```

This will test:
- ✓ Health check
- ✓ Single text embedding
- ✓ Batch embedding
- ✓ Similarity computation
- ✓ Performance benchmarking

## Python Client Example

```python
import requests
import numpy as np

# Generate embeddings
response = requests.post(
    "http://204.52.26.58:8000/embed",
    json={
        "text": ["First document", "Second document"],
        "normalize": True
    }
)

embeddings = np.array(response.json()["embeddings"])
print(f"Shape: {embeddings.shape}")  # (2, 1024)

# Compute cosine similarity
similarity = np.dot(embeddings[0], embeddings[1])
print(f"Similarity: {similarity:.4f}")
```

## Performance

Expected throughput on A100 80GB:
- **Single text**: ~50-100 texts/second
- **Batch (100 texts)**: ~500-1000 texts/second
- **Latency**: 10-50ms per request

Performance depends on:
- Text length
- Batch size
- GPU load
- Network latency

## Management

### View Logs
```bash
tail -f embedding_server.log
```

### Check Server Status
```bash
ps aux | grep embedding_server
```

### Stop Server
```bash
kill $(cat server.pid)
```

### Restart Server
```bash
./deploy.sh
```

## Troubleshooting

### Issue: Server won't start
**Solution**: Check logs
```bash
cat embedding_server.log
```

### Issue: CUDA out of memory
**Solution**: Reduce batch size or use a smaller model
```python
# In embedding_server.py, change model to:
model_name = "all-mpnet-base-v2"  # 768 dim, less memory
```

### Issue: Slow inference
**Solution**: Ensure GPU is being used
```bash
nvidia-smi  # Check GPU utilization
```

### Issue: Connection refused
**Solution**: Ensure port 8000 is open
```bash
netstat -tulpn | grep 8000
```

## Model Alternatives

You can change the model in `embedding_server.py` by modifying the `model_name` variable:

```python
# Fast, lightweight (384 dim)
model_name = "all-MiniLM-L6-v2"

# Balanced quality/speed (768 dim)
model_name = "all-mpnet-base-v2"

# Best quality (1024 dim) - Current
model_name = "BAAI/bge-large-en-v1.5"

# Multilingual (768 dim)
model_name = "paraphrase-multilingual-mpnet-base-v2"
```

## Cost Optimization

To minimize costs:
1. **Use batch requests** - Much more efficient than single requests
2. **Cache embeddings** - Store frequently used embeddings
3. **Stop pod when not in use** - ~$1.65/hour for A100
4. **Use smaller GPU** - RTX4090 (~$0.50/hour) for lighter workloads

## Security

For production use, consider adding:
1. **API Authentication** - API keys or OAuth
2. **Rate Limiting** - Prevent abuse
3. **HTTPS** - Use reverse proxy (nginx/caddy)
4. **Firewall** - Restrict access by IP

## Support

For issues or questions:
- Check logs: `embedding_server.log`
- Test with: `test_embedding_api.py`
- View docs: http://204.52.26.58:8000/docs
