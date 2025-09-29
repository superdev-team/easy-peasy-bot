# Simple Embedding API on A100 GPU

A simple embedding service running on A100 GPU with CrusoeCloud through Prime Intellect.

## 🚀 Quick Start

### Files Overview
- `embedding_server.py` - FastAPI-based embedding server using sentence-transformers
- `requirements.txt` - Python dependencies
- `setup_and_run.sh` - Automated setup and deployment script
- `test_embedding_api.py` - Comprehensive API testing script
- `README.md` - This file

### Setup Instructions

1. **Transfer files to the A100 pod** (once SSH is available):
```bash
# Files will be transferred to the pod via SSH
scp embedding_server.py requirements.txt setup_and_run.sh test_embedding_api.py user@<pod-ip>:~/
```

2. **Run the setup script**:
```bash
chmod +x setup_and_run.sh
./setup_and_run.sh
```

3. **Manual setup** (alternative):
```bash
# Install dependencies
pip3 install -r requirements.txt

# Start the server
python3 embedding_server.py
```

## 🔌 API Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Single Text Embedding
```bash
curl -X POST "http://localhost:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello, world!", "normalize": true}'
```

### Batch Text Embedding
```bash
curl -X POST "http://localhost:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"text": ["First sentence", "Second sentence"], "normalize": true}'
```

### GPU Information
```bash
curl http://localhost:8000/gpu-info
```

### API Documentation
Visit: `http://<pod-ip>:8000/docs`

## 🧪 Testing

Run the comprehensive test suite:
```bash
python3 test_embedding_api.py
```

Or test with a remote server:
```bash
python3 test_embedding_api.py http://<pod-ip>:8000
```

## ⚙️ Technical Details

- **Model**: `all-MiniLM-L6-v2` (384 dimensions, fast and efficient)
- **GPU**: A100 80GB PCIe on CrusoeCloud
- **Framework**: FastAPI + sentence-transformers + PyTorch
- **CUDA**: Version 12.6 with PyTorch 2.7

## 📊 Performance

The API includes benchmarking capabilities. Typical performance on A100:
- Single embedding: ~5-20ms
- Batch processing: Significant speedup with GPU utilization

## 🔧 Configuration

The embedding model can be changed by modifying the `model_name` variable in `embedding_server.py`. Popular alternatives:
- `all-mpnet-base-v2` (768 dims, higher quality)
- `all-distilroberta-v1` (768 dims, good balance)
- `paraphrase-MiniLM-L6-v2` (384 dims, similar to current)

## 🌐 External Access

The server runs on `0.0.0.0:8000` and accepts connections from any IP. To access from outside:
1. Get the pod's external IP from Prime Intellect
2. Use port 8000 (mapped automatically)
3. Test: `curl http://<external-ip>:8000/health`

## 💰 Cost Information

- **Provider**: CrusoeCloud
- **Instance**: 1x A100 80GB + 12 vCPUs + 120GB RAM
- **Cost**: $1.65/hour
- **Storage**: 880GB ephemeral disk

## 🛠️ Troubleshooting

1. **Model not loading**: Check GPU availability with `/gpu-info`
2. **Out of memory**: Reduce batch size or use smaller model
3. **Connection issues**: Ensure all ports are accessible
4. **Performance issues**: Monitor GPU utilization with `nvidia-smi`

## 📝 Example Usage

```python
import requests

# Test the API
response = requests.post(
    "http://localhost:8000/embed",
    json={"text": "Your text here", "normalize": True}
)

embedding = response.json()["embeddings"][0]
print(f"Embedding dimensions: {len(embedding)}")
```

## 🔄 Cleanup

When done, remember to terminate the pod to avoid charges:
```bash
# This will be done through Prime Intellect interface
```