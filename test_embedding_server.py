#!/usr/bin/env python3
"""
Test script for A100 Embedding Server
Demonstrates various usage patterns
"""

import requests
import json
import time
import numpy as np
from typing import List

class EmbeddingClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        
    def health_check(self) -> dict:
        """Check server health"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def embed(self, texts: List[str], normalize: bool = True) -> dict:
        """Generate embeddings for texts"""
        data = {
            "texts": texts,
            "normalize": normalize
        }
        response = requests.post(
            f"{self.base_url}/embed",
            json=data,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()
        return response.json()
    
    def benchmark(self) -> dict:
        """Run server benchmark"""
        response = requests.get(f"{self.base_url}/benchmark")
        response.raise_for_status()
        return response.json()
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def main():
    # Update this with your pod's IP address
    POD_IP = "YOUR_POD_IP"  # Replace with actual IP from: ssh root@IP -p 1234 "curl ifconfig.me"
    server_url = f"http://{POD_IP}:8000"
    
    print(f"🧪 Testing A100 Embedding Server at: {server_url}")
    print("=" * 60)
    
    client = EmbeddingClient(server_url)
    
    try:
        # 1. Health check
        print("1️⃣ Health Check")
        health = client.health_check()
        print(f"   Status: {health['status']}")
        print(f"   Device: {health['device']}")
        print(f"   Model: {health['model_name']}")
        print(f"   GPU Available: {health['gpu_available']}")
        print()
        
        # 2. Basic embedding test
        print("2️⃣ Basic Embedding Test")
        test_texts = [
            "Hello world",
            "How are you today?",
            "Machine learning is fascinating"
        ]
        
        result = client.embed(test_texts)
        print(f"   Processed {len(test_texts)} texts")
        print(f"   Model: {result['model']}")
        print(f"   Dimensions: {result['dimensions']}")
        print(f"   Processing time: {result['processing_time']:.3f}s")
        print()
        
        # 3. Semantic similarity test
        print("3️⃣ Semantic Similarity Test")
        similarity_texts = [
            "The cat sat on the mat",
            "A feline rested on a rug",
            "The dog ran in the park",
            "Machine learning algorithms"
        ]
        
        sim_result = client.embed(similarity_texts)
        embeddings = sim_result['embeddings']
        
        print("   Similarity Matrix:")
        print("   " + " " * 25 + "Text 1  Text 2  Text 3  Text 4")
        for i, text1 in enumerate(similarity_texts):
            row = f"   {text1:<25}"
            for j, text2 in enumerate(similarity_texts):
                similarity = client.cosine_similarity(embeddings[i], embeddings[j])
                row += f" {similarity:6.3f}"
            print(row)
        print()
        
        # 4. Batch processing test
        print("4️⃣ Batch Processing Test")
        large_batch = [f"This is test sentence number {i}" for i in range(20)]
        
        start_time = time.time()
        batch_result = client.embed(large_batch)
        batch_time = time.time() - start_time
        
        print(f"   Processed {len(large_batch)} texts in {batch_time:.3f}s")
        print(f"   Server processing time: {batch_result['processing_time']:.3f}s")
        print(f"   Throughput: {len(large_batch) / batch_time:.1f} texts/sec (total)")
        print()
        
        # 5. Server benchmark
        print("5️⃣ Server Benchmark")
        benchmark_result = client.benchmark()
        print(f"   Texts processed: {benchmark_result['texts_processed']}")
        print(f"   Processing time: {benchmark_result['processing_time']}")
        print(f"   Throughput: {benchmark_result['throughput']}")
        print(f"   Device: {benchmark_result['device']}")
        print()
        
        print("✅ All tests completed successfully!")
        
    except requests.exceptions.ConnectionError:
        print(f"❌ Could not connect to server at {server_url}")
        print("   Make sure:")
        print(f"   1. Server is running on your pod")
        print(f"   2. Update POD_IP variable with correct IP address")
        print(f"   3. Port 8000 is accessible")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")

def curl_examples():
    """Print curl examples for manual testing"""
    print("\n" + "=" * 60)
    print("📋 Manual Testing with curl")
    print("=" * 60)
    print("Replace YOUR_POD_IP with your actual pod IP address")
    print()
    
    print("Health check:")
    print('curl "http://YOUR_POD_IP:8000/health"')
    print()
    
    print("Single text embedding:")
    print('curl -X POST "http://YOUR_POD_IP:8000/embed" \\')
    print('     -H "Content-Type: application/json" \\')
    print('     -d \'{"texts": ["Hello world"]}\'')
    print()
    
    print("Multiple texts:")
    print('curl -X POST "http://YOUR_POD_IP:8000/embed" \\')
    print('     -H "Content-Type: application/json" \\')
    print('     -d \'{"texts": ["Hello world", "How are you?", "Machine learning is cool"]}\'')
    print()
    
    print("Benchmark:")
    print('curl "http://YOUR_POD_IP:8000/benchmark"')
    print()
    
    print("API Documentation:")
    print('Open in browser: http://YOUR_POD_IP:8000/docs')
    print()

if __name__ == "__main__":
    main()
    curl_examples()