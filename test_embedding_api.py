import requests
import json
import time

# Configuration
BASE_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint"""
    print("\n=== Testing Health Endpoint ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_single_embedding():
    """Test embedding a single text"""
    print("\n=== Testing Single Text Embedding ===")
    payload = {
        "text": "Hello, this is a test sentence for embedding.",
        "normalize": True
    }
    
    response = requests.post(f"{BASE_URL}/embed", json=payload)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"Model: {data['model']}")
        print(f"Dimension: {data['dimension']}")
        print(f"Processing Time: {data['processing_time']:.4f}s")
        print(f"Embedding shape: {len(data['embeddings'])} x {len(data['embeddings'][0])}")
        print(f"First 5 values: {data['embeddings'][0][:5]}")
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_batch_embedding():
    """Test embedding multiple texts"""
    print("\n=== Testing Batch Embedding ===")
    payload = {
        "text": [
            "The cat sits on the mat.",
            "A dog plays in the park.",
            "Machine learning is fascinating.",
            "Natural language processing is a subfield of AI."
        ],
        "normalize": True
    }
    
    response = requests.post(f"{BASE_URL}/embed", json=payload)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"Model: {data['model']}")
        print(f"Dimension: {data['dimension']}")
        print(f"Processing Time: {data['processing_time']:.4f}s")
        print(f"Number of embeddings: {len(data['embeddings'])}")
        print(f"Throughput: {len(payload['text']) / data['processing_time']:.2f} texts/second")
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_similarity():
    """Test similarity computation"""
    print("\n=== Testing Similarity Computation ===")
    
    # Similar texts
    response1 = requests.post(
        f"{BASE_URL}/similarity",
        params={
            "text1": "The cat sits on the mat",
            "text2": "A cat is sitting on a mat"
        }
    )
    
    # Dissimilar texts
    response2 = requests.post(
        f"{BASE_URL}/similarity",
        params={
            "text1": "The cat sits on the mat",
            "text2": "Machine learning is fascinating"
        }
    )
    
    if response1.status_code == 200 and response2.status_code == 200:
        sim1 = response1.json()
        sim2 = response2.json()
        
        print(f"Similar texts similarity: {sim1['similarity']:.4f}")
        print(f"Dissimilar texts similarity: {sim2['similarity']:.4f}")
        return True
    else:
        print(f"Error in similarity test")
        return False

def test_performance():
    """Test performance with larger batch"""
    print("\n=== Testing Performance ===")
    
    # Generate test texts
    test_texts = [f"This is test sentence number {i} for performance testing." for i in range(100)]
    
    payload = {
        "text": test_texts,
        "normalize": True
    }
    
    start_time = time.time()
    response = requests.post(f"{BASE_URL}/embed", json=payload)
    total_time = time.time() - start_time
    
    if response.status_code == 200:
        data = response.json()
        print(f"Processed {len(test_texts)} texts")
        print(f"Total time: {total_time:.4f}s")
        print(f"Throughput: {len(test_texts) / total_time:.2f} texts/second")
        print(f"Server processing time: {data['processing_time']:.4f}s")
        return True
    else:
        print(f"Error: {response.text}")
        return False

if __name__ == "__main__":
    print("Starting Embedding API Tests")
    print("=" * 50)
    
    # Wait a bit for server to be ready
    time.sleep(2)
    
    tests = [
        ("Health Check", test_health),
        ("Single Embedding", test_single_embedding),
        ("Batch Embedding", test_batch_embedding),
        ("Similarity", test_similarity),
        ("Performance", test_performance)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"Error in {test_name}: {str(e)}")
            results.append((test_name, False))
    
    print("\n" + "=" * 50)
    print("Test Results Summary")
    print("=" * 50)
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    passed = sum(1 for _, result in results if result)
    print(f"\nTotal: {passed}/{len(results)} tests passed")
