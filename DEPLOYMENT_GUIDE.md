# 🚀 Embedding Server Deployment Guide

## Quick Start (Recommended)

### Option 1: One-Command Deploy
Access your pod and run this single command:

```bash
curl -s https://raw.githubusercontent.com/user/repo/main/quick_deploy.py > quick_deploy.py && python3 quick_deploy.py
```

### Option 2: Manual Deployment via Jupyter

1. **Access Jupyter Interface**
   - Open: http://204.52.26.58:8888
   - Use your Jupyter password if prompted

2. **Open Terminal in Jupyter**
   - New → Terminal

3. **Copy and run the deployment script**:

```bash
# Create the quick deploy script
cat > quick_deploy.py << 'EOF'
[Content of quick_deploy.py file]
EOF

# Run it
python3 quick_deploy.py
```

## 🔗 Access Information

Your A100 GPU Pod:
- **SSH**: `root@204.52.26.58 -p 1234`
- **Jupyter**: http://204.52.26.58:8888
- **IP**: 204.52.26.58

Once deployed, your embedding API will be available at:
- **API Endpoint**: http://204.52.26.58:8000
- **Interactive Docs**: http://204.52.26.58:8000/docs
- **Health Check**: http://204.52.26.58:8000/health

## 📋 Manual Step-by-Step Instructions

If you prefer to do it manually:

### 1. Connect to Your Pod
```bash
# Via SSH (if you have the keys set up)
ssh root@204.52.26.58 -p 1234

# Or use the Jupyter interface at http://204.52.26.58:8888
```

### 2. Install Dependencies
```bash
pip install fastapi uvicorn sentence-transformers torch psutil pydantic python-multipart
```

### 3. Create Server File
```bash
# Copy the embedding_server.py content (see file in this directory)
nano embedding_server.py
```

### 4. Start the Server
```bash
python3 embedding_server.py
```

## 🧪 Testing Your API

Once the server is running, test it:

### Health Check
```bash
curl http://204.52.26.58:8000/health
```

### Single Text Embedding
```bash
curl -X POST "http://204.52.26.58:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"texts": "Hello world"}'
```

### Batch Embedding
```bash
curl -X POST "http://204.52.26.58:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Hello world", "How are you?", "Machine learning is awesome"]}'
```

### Model Information
```bash
curl http://204.52.26.58:8000/model/info
```

## 🎯 API Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/` | GET | Basic info and links |
| `/health` | GET | Health status and system info |
| `/model/info` | GET | Model details and GPU usage |
| `/embed` | POST | Generate embeddings for text(s) |
| `/docs` | GET | Interactive API documentation |

## 📊 Expected Performance

On your A100 GPU:
- **Model**: all-MiniLM-L6-v2 (384 dimensions)
- **Speed**: ~1000 texts/second for short texts
- **Memory**: ~2GB GPU memory
- **Batch size**: Up to 100 texts per request

## 🔧 Customization Options

You can modify the model by changing the `model_name` variable in the code:

- `all-MiniLM-L6-v2`: Fast, good quality (384d)
- `all-mpnet-base-v2`: Higher quality, slower (768d)
- `all-distilroberta-v1`: Balanced (768d)

## 🆘 Troubleshooting

### Port Already in Use
```bash
# Kill any process using port 8000
sudo lsof -ti:8000 | xargs kill -9
```

### GPU Not Detected
```bash
# Check GPU status
nvidia-smi
python3 -c "import torch; print(torch.cuda.is_available())"
```

### Memory Issues
```bash
# Clear GPU cache
python3 -c "import torch; torch.cuda.empty_cache()"
```

## 📚 Usage Examples

### Python Client
```python
import requests

# Single embedding
response = requests.post("http://204.52.26.58:8000/embed", 
                        json={"texts": "Hello world"})
embedding = response.json()["embeddings"][0]

# Batch embeddings
response = requests.post("http://204.52.26.58:8000/embed",
                        json={"texts": ["Text 1", "Text 2", "Text 3"]})
embeddings = response.json()["embeddings"]
```

### JavaScript/Node.js
```javascript
const response = await fetch('http://204.52.26.58:8000/embed', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({texts: 'Hello world'})
});
const data = await response.json();
const embedding = data.embeddings[0];
```

### cURL Examples
```bash
# Health check
curl http://204.52.26.58:8000/health

# Single text
curl -X POST "http://204.52.26.58:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"texts": "Your text here"}'

# Multiple texts
curl -X POST "http://204.52.26.58:8000/embed" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Text 1", "Text 2", "Text 3"]}'
```

## 🎉 Success Indicators

You'll know everything is working when you see:
- ✅ Model loaded successfully
- ✅ GPU detected and available
- ✅ Server running on port 8000
- ✅ Health endpoint returns "healthy"
- ✅ Embedding requests return 200 status codes

## 💡 Next Steps

Once your embedding server is running, you can:
1. Integrate it into your applications
2. Use it for semantic search, RAG, or similarity tasks
3. Scale by creating multiple pods behind a load balancer
4. Switch to different embedding models as needed

Need help? Check the interactive docs at http://204.52.26.58:8000/docs