"""
Debug script to find correct Foundry API format.
"""

import requests
import json

BASE_URL = "http://127.0.0.1:55538"

def test_endpoints():
    """Test various endpoints to find API format."""
    print("=" * 60)
    print("Foundry API Debug")
    print("=" * 60)
    
    # 1. Check root endpoint
    print("\n1. Checking root endpoint...")
    try:
        r = requests.get(f"{BASE_URL}/", timeout=5)
        print(f"   GET /: {r.status_code}")
        if r.status_code == 200:
            print(f"   Response: {r.text[:500]}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # 2. Check common endpoints
    print("\n2. Checking common API endpoints...")
    endpoints = [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/completions",
        "/api/generate",
        "/api/chat",
        "/health",
        "/api/v1/chat/completions",
        "/chat",
        "/generate",
    ]
    
    for ep in endpoints:
        try:
            r = requests.get(f"{BASE_URL}{ep}", timeout=3)
            print(f"   GET {ep}: {r.status_code}")
        except Exception as e:
            print(f"   GET {ep}: Error - {type(e).__name__}")

def test_chat_formats():
    """Test different chat request formats."""
    print("\n" + "=" * 60)
    print("3. Testing Chat Request Formats")
    print("=" * 60)
    
    url = f"{BASE_URL}/v1/chat/completions"
    
    # Format 1: Standard OpenAI
    formats = [
        {
            "name": "OpenAI Standard",
            "payload": {
                "model": "qwen2.5-coder:14b-trtrtx-gpu:2",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10
            }
        },
        {
            "name": "Without model",
            "payload": {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10
            }
        },
        {
            "name": "Simple prompt",
            "payload": {
                "prompt": "hi",
                "max_tokens": 10
            }
        },
        {
            "name": "With stream false",
            "payload": {
                "model": "qwen2.5-coder:14b-trtrtx-gpu:2",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "stream": False
            }
        },
        {
            "name": "Different model name format",
            "payload": {
                "model": "qwen2.5-coder",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10
            }
        },
    ]
    
    for fmt in formats:
        print(f"\n   Testing: {fmt['name']}")
        print(f"   Payload: {json.dumps(fmt['payload'], indent=2)[:200]}")
        try:
            r = requests.post(
                url,
                json=fmt['payload'],
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            print(f"   Status: {r.status_code}")
            print(f"   Response: {r.text[:300]}")
            if r.status_code == 200:
                print("   ✅ SUCCESS!")
                return fmt
        except Exception as e:
            print(f"   Error: {e}")
    
    return None

def test_completions_endpoint():
    """Test completions endpoint (non-chat)."""
    print("\n" + "=" * 60)
    print("4. Testing Completions Endpoint")
    print("=" * 60)
    
    url = f"{BASE_URL}/v1/completions"
    
    payload = {
        "model": "qwen2.5-coder:14b-trtrtx-gpu:2",
        "prompt": "def hello():",
        "max_tokens": 20
    }
    
    print(f"   URL: {url}")
    print(f"   Payload: {json.dumps(payload)}")
    
    try:
        r = requests.post(url, json=payload, timeout=30)
        print(f"   Status: {r.status_code}")
        print(f"   Response: {r.text[:500]}")
    except Exception as e:
        print(f"   Error: {e}")

def test_ollama_format():
    """Test Ollama-style API."""
    print("\n" + "=" * 60)
    print("5. Testing Ollama-style Endpoints")
    print("=" * 60)
    
    endpoints = [
        ("/api/generate", {"model": "qwen2.5-coder:14b-trtrtx-gpu:2", "prompt": "hi", "stream": False}),
        ("/api/chat", {"model": "qwen2.5-coder:14b-trtrtx-gpu:2", "messages": [{"role": "user", "content": "hi"}], "stream": False}),
    ]
    
    for ep, payload in endpoints:
        url = f"{BASE_URL}{ep}"
        print(f"\n   POST {ep}")
        print(f"   Payload: {json.dumps(payload)[:200]}")
        try:
            r = requests.post(url, json=payload, timeout=30)
            print(f"   Status: {r.status_code}")
            print(f"   Response: {r.text[:300]}")
        except Exception as e:
            print(f"   Error: {e}")

if __name__ == "__main__":
    test_endpoints()
    test_chat_formats()
    test_completions_endpoint()
    test_ollama_format()
    
    print("\n" + "=" * 60)
    print("Done! Check which format returned 200 status.")
    print("=" * 60)
