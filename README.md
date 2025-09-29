# 🚀 Embedding Model API on A100 GPU

High-performance embedding API using **BAAI/bge-large-en-v1.5** (state-of-the-art 1024-dim embeddings) deployed on your A100 80GB GPU.

## 📦 What's Included

- **FastAPI Server** (`embedding_server.py`) - Production-ready API with GPU acceleration
- **Quick Setup Script** (`QUICK_SETUP.sh`) - One-command deployment
- **Test Scripts** - Comprehensive testing tools
- **Documentation** - Complete API reference and examples

## 🎯 Quick Start (Recommended)

**Option 1: One-Command Setup** (Fastest)

SSH into your pod and run:

```bash
ssh root@204.52.26.58 -p 1234

# Download and run the setup script
curl -sSL https://raw.githubusercontent.com/YOUR_REPO/QUICK_SETUP.sh | bash

# Or if you have the files locally:
bash QUICK_SETUP.sh
```

**Option 2: Manual Copy-Paste**

1. SSH into your pod:
```bash
ssh root@204.52.26.58 -p 1234
```

2. Copy the entire content of `QUICK_SETUP.sh` and paste it into your terminal

3. Wait 2-3 minutes for model download and initialization

## ✅ Verify Deployment

After deployment, test your API:

```bash
# Check health
curl http://localhost:8000/health

# Test embedding
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "normalize": true}'
```

## 📖 API Endpoints

### Health Check
```bash
GET http://204.52.26.58:8000/health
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

### Generate Embeddings (Single Text)
```bash
POST http://204.52.26.58:8000/embed
Content-Type: application/json

{
  "text": "What is artificial intelligence?",
  "normalize": true
}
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

### Generate Embeddings (Batch)
```bash
POST http://204.52.26.58:8000/embed
Content-Type: application/json

{
  "text": [
    "First document",
    "Second document",
    "Third document"
  ],
  "normalize": true
}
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

### Compute Similarity
```bash
POST http://204.52.26.58:8000/similarity?text1=The%20cat%20sits&text2=A%20cat%20is%20sitting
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

### Interactive Documentation
Visit: **http://204.52.26.58:8000/docs**

## 💻 Code Examples

### Python
```python
import requests
import numpy as np

# Single text
response = requests.post(
    "http://204.52.26.58:8000/embed",
    json={"text": "Hello world", "normalize": True}
)
embedding = response.json()["embeddings"][0]
print(f"Embedding dimension: {len(embedding)}")

# Batch processing
texts = ["Document 1", "Document 2", "Document 3"]
response = requests.post(
    "http://204.52.26.58:8000/embed",
    json={"text": texts, "normalize": True}
)
embeddings = np.array(response.json()["embeddings"])
print(f"Shape: {embeddings.shape}")  # (3, 1024)

# Compute similarities
similarity_matrix = np.dot(embeddings, embeddings.T)
print(similarity_matrix)
```

### JavaScript
```javascript
// Single text
const response = await fetch('http://204.52.26.58:8000/embed', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    text: 'Hello world',
    normalize: true
  })
});
const data = await response.json();
console.log('Embedding:', data.embeddings[0]);

// Batch processing
const texts = ['Doc 1', 'Doc 2', 'Doc 3'];
const batchResponse = await fetch('http://204.52.26.58:8000/embed', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    text: texts,
    normalize: true
  })
});
const batchData = await batchResponse.json();
console.log('Embeddings:', batchData.embeddings);
```

### cURL
```bash
# Single text
curl -X POST http://204.52.26.58:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "normalize": true}'

# Batch
curl -X POST http://204.52.26.58:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text": ["Doc 1", "Doc 2", "Doc 3"], "normalize": true}'

# Similarity
curl -X POST "http://204.52.26.58:8000/similarity?text1=Hello&text2=Hi"
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# On the pod
python3 test_embedding_api.py

# Or use the bash test script
bash test_api.sh localhost:8000

# Or test from external machine
bash test_api.sh 204.52.26.58:8000
```

## 📊 Performance

### Expected Throughput on A100 80GB:
- **Single requests**: 50-100 texts/second
- **Batch (100 texts)**: 500-1000 texts/second  
- **Latency**: 10-50ms per request

### Optimization Tips:
1. **Use batch requests** - Process multiple texts in one request
2. **Normalize embeddings** - Set `normalize: true` for similarity comparisons
3. **Reuse connections** - Use HTTP keep-alive
4. **Cache frequent embeddings** - Store commonly used embeddings

## 🔧 Management

### View Logs
```bash
tail -f embedding_server.log
```

### Check Status
```bash
ps -p $(cat server.pid)
```

### Stop Server
```bash
kill $(cat server.pid)
```

### Restart Server
```bash
python3 embedding_server.py &
```

## 🎛️ Configuration

### Change Model

Edit `embedding_server.py` and modify the `model_name` variable:

```python
# Fast, lightweight (384 dimensions)
model_name = "all-MiniLM-L6-v2"

# Balanced quality/speed (768 dimensions)
model_name = "all-mpnet-base-v2"

# Best quality (1024 dimensions) - Current default
model_name = "BAAI/bge-large-en-v1.5"

# Multilingual support (768 dimensions)
model_name = "paraphrase-multilingual-mpnet-base-v2"
```

### Change Port

Modify the last line in `embedding_server.py`:

```python
uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
```

## 🔒 Production Considerations

### Security
- Add API authentication (API keys, OAuth)
- Use HTTPS (set up reverse proxy with nginx/caddy)
- Implement rate limiting
- Restrict access by IP address

### Monitoring
- Set up logging aggregation
- Monitor GPU memory usage
- Track request latency and throughput
- Set up alerts for errors

### Scaling
- Use load balancer for multiple replicas
- Implement request queuing
- Add caching layer (Redis)
- Consider async processing for large batches

## 💰 Cost Optimization

- **A100 80GB**: $1.65/hour - Best for production workloads
- **RTX4090 24GB**: ~$0.50/hour - Good for lighter workloads
- **RTX3090 24GB**: ~$0.40/hour - Budget option

**Tips:**
1. Stop pod when not in use
2. Use batch processing to maximize throughput
3. Cache frequently requested embeddings
4. Monitor GPU utilization

## 📚 Use Cases

### Semantic Search
```python
# Embed documents
docs = ["Doc about AI", "Doc about ML", "Doc about cats"]
doc_embeddings = get_embeddings(docs)

# Embed query
query = "artificial intelligence"
query_embedding = get_embeddings([query])[0]

# Find most similar
similarities = np.dot(doc_embeddings, query_embedding)
top_doc = docs[np.argmax(similarities)]
```

### Clustering
```python
from sklearn.cluster import KMeans

# Get embeddings
texts = [...]  # Your texts
embeddings = get_embeddings(texts)

# Cluster
kmeans = KMeans(n_clusters=5)
clusters = kmeans.fit_predict(embeddings)
```

### Classification
```python
from sklearn.linear_model import LogisticRegression

# Train
train_embeddings = get_embeddings(train_texts)
clf = LogisticRegression()
clf.fit(train_embeddings, train_labels)

# Predict
test_embeddings = get_embeddings(test_texts)
predictions = clf.predict(test_embeddings)
```

## 🐛 Troubleshooting

### Server won't start
```bash
# Check logs
cat embedding_server.log

# Check port availability
netstat -tulpn | grep 8000

# Kill existing process
pkill -f embedding_server.py
```

### CUDA out of memory
- Reduce batch size
- Use smaller model (all-MiniLM-L6-v2)
- Restart server to clear GPU memory

### Slow inference
```bash
# Check GPU usage
nvidia-smi

# Ensure model is on GPU
grep "Using device: cuda" embedding_server.log
```

### Connection refused
- Check firewall settings
- Verify server is running: `ps aux | grep embedding_server`
- Check port binding: `netstat -tulpn | grep 8000`

## 📞 Support

For issues or questions:
1. Check logs: `tail -f embedding_server.log`
2. Run tests: `python3 test_embedding_api.py`
3. View API docs: http://204.52.26.58:8000/docs

## 📄 Files

- **embedding_server.py** - Main API server
- **QUICK_SETUP.sh** - One-command deployment script
- **requirements.txt** - Python dependencies
- **test_embedding_api.py** - Python test suite
- **test_api.sh** - Bash test script
- **DEPLOYMENT_GUIDE.md** - Detailed deployment guide
- **README.md** - This file

## 🎓 Model Information

**BAAI/bge-large-en-v1.5**
- **Source**: Beijing Academy of Artificial Intelligence
- **Dimensions**: 1024
- **Language**: English
- **Performance**: State-of-the-art on MTEB benchmark
- **Use Cases**: General-purpose text embeddings
- **Paper**: https://arxiv.org/abs/2309.07597

---

**Ready to deploy?** Run `QUICK_SETUP.sh` on your A100 pod! 🚀
