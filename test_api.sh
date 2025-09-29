#!/bin/bash
# Simple API Test Script

HOST="${1:-localhost:8000}"

echo "========================================"
echo "Testing Embedding API: $HOST"
echo "========================================"

# Test 1: Health Check
echo ""
echo "[1/4] Testing Health Endpoint..."
echo "Command: curl http://$HOST/health"
curl -s http://$HOST/health | python3 -m json.tool
echo ""

# Test 2: Single Text Embedding
echo "[2/4] Testing Single Text Embedding..."
echo "Command: curl -X POST http://$HOST/embed -H 'Content-Type: application/json' -d '{...}'"
curl -s -X POST http://$HOST/embed \
  -H "Content-Type: application/json" \
  -d '{
    "text": "What is artificial intelligence?",
    "normalize": true
  }' | python3 -c "import sys, json; data=json.load(sys.stdin); print(f\"Model: {data['model']}\nDimension: {data['dimension']}\nProcessing Time: {data['processing_time']:.4f}s\nEmbedding (first 5): {data['embeddings'][0][:5]}\")"
echo ""

# Test 3: Batch Embedding
echo "[3/4] Testing Batch Embedding..."
echo "Command: curl -X POST http://$HOST/embed -H 'Content-Type: application/json' -d '{...}'"
curl -s -X POST http://$HOST/embed \
  -H "Content-Type: application/json" \
  -d '{
    "text": [
      "The cat sits on the mat",
      "A dog plays in the park",
      "Machine learning is fascinating"
    ],
    "normalize": true
  }' | python3 -c "import sys, json; data=json.load(sys.stdin); print(f\"Model: {data['model']}\nDimension: {data['dimension']}\nTexts Processed: {len(data['embeddings'])}\nProcessing Time: {data['processing_time']:.4f}s\nThroughput: {len(data['embeddings'])/data['processing_time']:.2f} texts/sec\")"
echo ""

# Test 4: Similarity
echo "[4/4] Testing Similarity Computation..."
echo "Command: curl -X POST 'http://$HOST/similarity?text1=...&text2=...'"
curl -s -X POST "http://$HOST/similarity?text1=The%20cat%20sits%20on%20mat&text2=A%20cat%20is%20sitting%20on%20a%20mat" | python3 -m json.tool
echo ""

echo "========================================"
echo "✓ All tests completed!"
echo "========================================"
echo ""
echo "API Documentation: http://$HOST/docs"
