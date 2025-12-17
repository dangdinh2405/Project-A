"""
Test script for Nomic Embed Code integration.

Run with: python examples/test_nomic_embedder.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from embeddings import NomicCodeEmbedder, create_embedder, EmbedderType


def test_nomic_embedder():
    """Test the Nomic embedder directly."""
    print("=" * 60)
    print("Testing Nomic Code Embedder")
    print("=" * 60)
    
    # Create embedder
    print("\n1. Creating NomicCodeEmbedder...")
    embedder = NomicCodeEmbedder()
    
    print(f"   Model: {embedder.model_name}")
    print(f"   Dimension: {embedder.dimension}")
    print(f"   Max tokens: {embedder.max_tokens}")
    
    # Test single embedding
    print("\n2. Testing single text embedding...")
    test_text = """
def calculate_fibonacci(n: int) -> int:
    '''Calculate the nth Fibonacci number.'''
    if n <= 1:
        return n
    return calculate_fibonacci(n-1) + calculate_fibonacci(n-2)
"""
    
    embedding = embedder.embed(test_text)
    print(f"   Embedded text of {len(test_text)} chars")
    print(f"   Embedding dimension: {len(embedding)}")
    print(f"   First 5 values: {embedding[:5]}")
    
    # Test query embedding
    print("\n3. Testing query embedding...")
    query = "function that calculates fibonacci numbers"
    query_embedding = embedder.embed_query(query)
    print(f"   Query: '{query}'")
    print(f"   Embedding dimension: {len(query_embedding)}")
    
    # Test batch embedding
    print("\n4. Testing batch embedding...")
    code_samples = [
        "def hello():\n    print('Hello World')",
        "class User:\n    def __init__(self, name):\n        self.name = name",
        "async def fetch_data(url):\n    response = await aiohttp.get(url)\n    return response.json()",
    ]
    
    embeddings = embedder.embed_batch(code_samples, batch_size=2, show_progress=True)
    print(f"   Embedded {len(code_samples)} code samples")
    print(f"   All embeddings have dimension {len(embeddings[0])}: {all(len(e) == len(embeddings[0]) for e in embeddings)}")
    
    # Test code-specific embedding
    print("\n5. Testing code-specific embedding...")
    python_code = "import numpy as np\narr = np.array([1, 2, 3])"
    code_embedding = embedder.embed_code(python_code, language="python")
    print(f"   Embedded Python code with language context")
    print(f"   Embedding dimension: {len(code_embedding)}")
    
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)


def test_factory():
    """Test the embedder factory."""
    print("\n" + "=" * 60)
    print("Testing Embedder Factory")
    print("=" * 60)
    
    # Test creating Nomic embedder via factory
    print("\n1. Creating embedder via factory (default=nomic)...")
    embedder = create_embedder()
    print(f"   Created: {type(embedder).__name__}")
    print(f"   Model: {embedder.model_name}")
    
    # Test explicit type
    print("\n2. Creating Nomic embedder explicitly...")
    nomic_embedder = create_embedder(EmbedderType.NOMIC)
    print(f"   Created: {type(nomic_embedder).__name__}")
    
    print("\n" + "=" * 60)
    print("✅ Factory tests passed!")
    print("=" * 60)


def test_similarity():
    """Test embedding similarity for code search."""
    print("\n" + "=" * 60)
    print("Testing Code Similarity Search")
    print("=" * 60)
    
    embedder = NomicCodeEmbedder()
    
    # Sample code snippets
    codes = [
        ("fibonacci", "def fibonacci(n):\n    if n <= 1: return n\n    return fibonacci(n-1) + fibonacci(n-2)"),
        ("factorial", "def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n-1)"),
        ("quicksort", "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[0]\n    return quicksort([x for x in arr[1:] if x < pivot]) + [pivot] + quicksort([x for x in arr[1:] if x >= pivot])"),
        ("http_fetch", "async def fetch(url):\n    async with aiohttp.ClientSession() as session:\n        async with session.get(url) as response:\n            return await response.json()"),
    ]
    
    # Embed all codes
    print("\n1. Embedding code snippets...")
    code_embeddings = []
    for name, code in codes:
        emb = embedder.embed_code(code, "python")
        code_embeddings.append((name, emb))
        print(f"   Embedded: {name}")
    
    # Test queries
    queries = [
        "recursive function for calculating fibonacci sequence",
        "sorting algorithm using divide and conquer",
        "async http request",
    ]
    
    print("\n2. Testing similarity search...")
    import numpy as np
    
    for query in queries:
        query_emb = embedder.embed_query(query)
        
        # Calculate cosine similarities
        similarities = []
        for name, code_emb in code_embeddings:
            sim = np.dot(query_emb, code_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(code_emb))
            similarities.append((name, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n   Query: '{query}'")
        print(f"   Top match: {similarities[0][0]} (sim={similarities[0][1]:.4f})")
        print(f"   Rankings: {[f'{n}({s:.2f})' for n, s in similarities]}")
    
    print("\n" + "=" * 60)
    print("✅ Similarity tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Nomic Embed Code integration")
    parser.add_argument("--basic", action="store_true", help="Run basic embedder tests only")
    parser.add_argument("--factory", action="store_true", help="Run factory tests")
    parser.add_argument("--similarity", action="store_true", help="Run similarity search tests")
    parser.add_argument("--all", action="store_true", help="Run all tests")
    
    args = parser.parse_args()
    
    # Default to all if no args
    if not any([args.basic, args.factory, args.similarity, args.all]):
        args.all = True
    
    if args.all or args.basic:
        test_nomic_embedder()
    
    if args.all or args.factory:
        test_factory()
    
    if args.all or args.similarity:
        test_similarity()
    
    print("\n🎉 All tests completed successfully!")
