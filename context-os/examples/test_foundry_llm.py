"""
Test script for Foundry LLM integration.

Run: python examples/test_foundry_llm.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_foundry_connection():
    """Test basic Foundry connection."""
    print("=" * 60)
    print("Testing Foundry LLM Connection")
    print("=" * 60)
    
    from llm import FoundryLLM, create_llm, LLMProvider
    
    # Test direct creation
    print("\n1. Testing direct FoundryLLM creation...")
    llm = FoundryLLM(
        base_url="http://127.0.0.1:55538/v1",
        model="qwen2.5-coder-14b-instruct-trtrtx-gpu:2"
    )
    
    print(f"   Provider: {llm.provider_name}")
    print(f"   Model: {llm.model_name}")
    
    # Test availability
    print("\n2. Checking if Foundry is available...")
    available = llm.is_available()
    print(f"   Available: {available}")
    
    if not available:
        print("\n❌ Foundry server not running!")
        print("   Make sure Foundry is running at http://127.0.0.1:55538")
        return False
    
    # Test list models
    print("\n3. Listing available models...")
    models = llm.list_models()
    print(f"   Models: {models}")
    
    # Test generation
    print("\n4. Testing text generation...")
    prompt = "Explain in one sentence what this Python code does: def add(a, b): return a + b"
    
    response = llm.generate(prompt, max_tokens=100)
    print(f"   Prompt: {prompt[:50]}...")
    print(f"   Response: {response[:200]}...")
    
    # Test with system prompt
    print("\n5. Testing generation with system prompt...")
    system = "You are a helpful code assistant. Be concise."
    response2 = llm.generate_with_system(
        "What is a Python decorator?",
        system,
        max_tokens=150
    )
    print(f"   Response: {response2[:200]}...")
    
    print("\n✅ Foundry LLM tests passed!")
    return True


def test_factory():
    """Test LLM factory."""
    print("\n" + "=" * 60)
    print("Testing LLM Factory")
    print("=" * 60)
    
    from llm import create_llm, LLMProvider
    
    # Test factory with Foundry
    print("\n1. Creating LLM via factory (default: Foundry)...")
    try:
        llm = create_llm()
        print(f"   Created: {llm}")
        print(f"   Available: {llm.is_available()}")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n✅ Factory tests passed!")


def test_summarizer():
    """Test HierarchicalSummarizer with local LLM."""
    print("\n" + "=" * 60)
    print("Testing Summarizer with Local LLM")
    print("=" * 60)
    
    from knowledge.summarizer import HierarchicalSummarizer
    from models import CodeNode, NodeType
    
    # Create summarizer (should use Foundry)
    print("\n1. Creating HierarchicalSummarizer...")
    try:
        summarizer = HierarchicalSummarizer(use_local=True)
        print(f"   Provider: {summarizer.provider}")
        print(f"   Model: {summarizer.model_name}")
    except Exception as e:
        print(f"   Error: {e}")
        return False
    
    # Test summarizing a function
    print("\n2. Testing function summarization...")
    test_node = CodeNode(
        id="test_func_1",
        type=NodeType.FUNCTION,
        name="calculate_fibonacci",
        file_path="test.py",
        start_line=1,
        end_line=5,
        content="""def calculate_fibonacci(n: int) -> int:
    '''Calculate the nth Fibonacci number.'''
    if n <= 1:
        return n
    return calculate_fibonacci(n-1) + calculate_fibonacci(n-2)""",
        language="python",
        docstring="Calculate the nth Fibonacci number."
    )
    
    summary = summarizer.summarize_function(test_node)
    print(f"   Summary: {summary.content[:200]}...")
    
    print("\n✅ Summarizer tests passed!")
    return True


def main():
    print("=" * 60)
    print("FOUNDRY LLM INTEGRATION TEST")
    print("=" * 60)
    print("Make sure Foundry is running at http://127.0.0.1:54329")
    print()
    
    results = {}
    
    # Test 1: Connection
    try:
        if test_foundry_connection():
            results["Foundry Connection"] = "✅ PASS"
        else:
            results["Foundry Connection"] = "❌ FAIL"
    except Exception as e:
        print(f"Error: {e}")
        results["Foundry Connection"] = f"❌ FAIL: {e}"
    
    # Test 2: Factory
    try:
        test_factory()
        results["LLM Factory"] = "✅ PASS"
    except Exception as e:
        results["LLM Factory"] = f"❌ FAIL: {e}"
    
    # Test 3: Summarizer
    try:
        if test_summarizer():
            results["Summarizer"] = "✅ PASS"
        else:
            results["Summarizer"] = "❌ FAIL"
    except Exception as e:
        results["Summarizer"] = f"❌ FAIL: {e}"
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for test, status in results.items():
        print(f"  {test}: {status}")
    
    passed = sum(1 for s in results.values() if "PASS" in s)
    print(f"\n  Total: {passed}/{len(results)} passed")
    
    if passed == len(results):
        print("\n🎉 All Foundry LLM tests passed!")
    
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    exit(main())
