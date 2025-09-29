#!/usr/bin/env python3

import requests
import json
import time

def test_embedding_api(base_url="http://localhost:8000"):
    """Test the embedding API endpoints"""
    
    print(f"Testing Embedding API at {base_url}")
    print("=" * 50)
    
    # Test root endpoint
    print("\n1. Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test health endpoint
    print("\n2. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Status: {response.status_code}")
        health = response.json()
        print(f"Response: {json.dumps(health, indent=2)}")
        
        if not health.get("model_loaded"):
            print("❌ Model not loaded!")
            return False
        else:
            print("✅ Model loaded successfully!")
            
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    # Test GPU info
    print("\n3. Testing GPU info endpoint...")
    try:
        response = requests.get(f"{base_url}/gpu-info")
        print(f"Status: {response.status_code}")
        gpu_info = response.json()
        print(f"Response: {json.dumps(gpu_info, indent=2)}")
        
        if gpu_info.get("gpu_available"):
            print("✅ GPU is available!")
        else:
            print("⚠️  GPU not available, running on CPU")
            
    except Exception as e:
        print(f"Error: {e}")
    
    # Test single text embedding
    print("\n4. Testing single text embedding...")
    try:
        test_text = "This is a test sentence for embedding."
        payload = {"text": test_text, "normalize": True}
        
        response = requests.post(f"{base_url}/embed", json=payload)
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Model: {result['model']}")
            print(f"Dimensions: {result['dimensions']}")
            print(f"First 5 values: {result['embeddings'][0][:5]}")
            print("✅ Single text embedding successful!")
        else:
            print(f"❌ Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    # Test batch embedding
    print("\n5. Testing batch text embedding...")
    try:
        test_texts = [
            "This is the first test sentence.",
            "This is the second test sentence.",
            "This is the third test sentence."
        ]
        payload = {"text": test_texts, "normalize": True}
        
        response = requests.post(f"{base_url}/embed", json=payload)
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Model: {result['model']}")
            print(f"Dimensions: {result['dimensions']}")
            print(f"Number of embeddings: {len(result['embeddings'])}")
            print("✅ Batch embedding successful!")
        else:
            print(f"❌ Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 All tests passed! Embedding API is working correctly.")
    return True

def benchmark_embedding_api(base_url="http://localhost:8000", num_requests=10):
    """Benchmark the embedding API performance"""
    
    print(f"\nBenchmarking Embedding API ({num_requests} requests)")
    print("=" * 50)
    
    test_text = "This is a benchmark test sentence for measuring embedding performance."
    payload = {"text": test_text, "normalize": True}
    
    times = []
    
    for i in range(num_requests):
        start_time = time.time()
        try:
            response = requests.post(f"{base_url}/embed", json=payload)
            if response.status_code == 200:
                end_time = time.time()
                request_time = end_time - start_time
                times.append(request_time)
                print(f"Request {i+1}: {request_time:.3f}s")
            else:
                print(f"Request {i+1} failed: {response.status_code}")
        except Exception as e:
            print(f"Request {i+1} error: {e}")
    
    if times:
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        print(f"\nBenchmark Results:")
        print(f"Average time: {avg_time:.3f}s")
        print(f"Min time: {min_time:.3f}s")
        print(f"Max time: {max_time:.3f}s")
        print(f"Requests/sec: {1/avg_time:.1f}")

if __name__ == "__main__":
    import sys
    
    base_url = "http://localhost:8000"
    if len(sys.argv) > 1:
        base_url = sys.argv[1]
    
    # Wait a bit for server to be ready
    print("Waiting 5 seconds for server to be ready...")
    time.sleep(5)
    
    # Run tests
    success = test_embedding_api(base_url)
    
    if success:
        # Run benchmark if tests passed
        benchmark_embedding_api(base_url)
    else:
        print("❌ Tests failed, skipping benchmark")
        sys.exit(1)