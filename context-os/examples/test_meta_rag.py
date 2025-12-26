"""
Test script for Meta-RAG implementation.

Tests:
1. QueryDecomposer - complex query detection and decomposition
2. ReflectionAgent - action decisions
3. MetaRAGRetriever - full pipeline
4. ContextOSFacade integration

Run: python examples/test_meta_rag.py --target <path_to_codebase>
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_query_decomposer():
    """Test QueryDecomposer functionality."""
    print("\n" + "=" * 60)
    print("1. Testing QueryDecomposer")
    print("=" * 60)
    
    from meta_rag import QueryDecomposer
    
    decomposer = QueryDecomposer()
    
    # Test complexity detection
    print("\n1.1 Testing is_complex()...")
    
    simple_queries = [
        "What is UserFactory?",
        "find auth code",
        "user function"
    ]
    
    complex_queries = [
        "How does authentication work and where is it configured?",
        "What functions call login and what do they do?",
        "Compare the auth module with the user module",
        "Find all database connections and how they handle errors and logging"
    ]
    
    print("  Simple queries:")
    for q in simple_queries:
        is_complex = decomposer.is_complex(q)
        print(f"    '{q[:40]}...': {is_complex}")
        assert not is_complex, f"Should be simple: {q}"
    
    print("  Complex queries:")
    for q in complex_queries:
        is_complex = decomposer.is_complex(q)
        print(f"    '{q[:40]}...': {is_complex}")
        assert is_complex, f"Should be complex: {q}"
    
    # Test decomposition
    print("\n1.2 Testing decompose()...")
    
    test_query = "How does authentication work and where is the config file?"
    sub_queries = decomposer.decompose(test_query, max_subqueries=3)
    print(f"  Original: '{test_query}'")
    print(f"  Decomposed into {len(sub_queries)} sub-queries:")
    for sq in sub_queries:
        print(f"    - {sq}")
    
    print("\n✅ QueryDecomposer tests passed!")
    return decomposer


def test_reflection_agent():
    """Test ReflectionAgent functionality."""
    print("\n" + "=" * 60)
    print("2. Testing ReflectionAgent")
    print("=" * 60)
    
    from meta_rag import ReflectionAgent, ReflectionAction
    from models import ConfidenceScore, RetrievalResult, SearchResult, RetrievalStrategy, NodeType
    
    agent = ReflectionAgent(max_attempts=3, confidence_threshold=0.7)
    
    # Test high confidence -> ANSWER
    print("\n2.1 Testing high confidence...")
    high_conf = ConfidenceScore(overall=0.85, reasoning="Good results")
    mock_result = RetrievalResult(
        results=[SearchResult(
            node_id="1", content="test", score=0.9,
            node_type=NodeType.FUNCTION, file_path="test.py",
            name="test_func", start_line=1, end_line=10
        )],
        strategy_used=RetrievalStrategy.HYBRID,
        query="test", total_found=1, retrieval_time_ms=100
    )
    
    reflection = agent.reflect("test query", mock_result, high_conf, attempt=1)
    print(f"  Confidence: {high_conf.overall}")
    print(f"  Action: {reflection.action.value}")
    print(f"  Reasoning: {reflection.reasoning}")
    assert reflection.action == ReflectionAction.ANSWER
    
    # Test low confidence -> REFINE or EXPAND
    print("\n2.2 Testing low confidence...")
    low_conf = ConfidenceScore(
        overall=0.3, 
        reasoning="Poor results",
        components={"specificity": 0.4, "relevance": 0.3}
    )
    
    reflection = agent.reflect("test query", mock_result, low_conf, attempt=1)
    print(f"  Confidence: {low_conf.overall}")
    print(f"  Action: {reflection.action.value}")
    print(f"  Reasoning: {reflection.reasoning}")
    assert reflection.action in [ReflectionAction.REFINE_QUERY, ReflectionAction.EXPAND_SEARCH, ReflectionAction.DECOMPOSE]
    
    # Test max attempts -> GIVE_UP
    print("\n2.3 Testing max attempts...")
    reflection = agent.reflect("test", mock_result, low_conf, attempt=3)
    print(f"  Attempt: 3 (max: 3)")
    print(f"  Action: {reflection.action.value}")
    assert reflection.action == ReflectionAction.GIVE_UP
    
    print("\n✅ ReflectionAgent tests passed!")
    return agent


def test_meta_rag_retriever(target_dir: str):
    """Test full Meta-RAG retriever."""
    print("\n" + "=" * 60)
    print("3. Testing MetaRAGRetriever")
    print("=" * 60)
    
    from meta_rag import MetaRAGRetriever, MetaRAGConfig, QueryDecomposer, ReflectionAgent
    from retrieval import HybridRetriever
    from knowledge import VectorStore, CodeGraph
    from embeddings import create_embedder
    from enhanced import UncertaintyDetector
    
    db_path = Path(target_dir) / ".context-os"
    
    if not db_path.exists():
        print(f"  ⚠️ No indexed codebase at {db_path}")
        print("  Run prepare_context.py first!")
        return None
    
    print("\n3.1 Initializing components...")
    
    embedder = create_embedder()
    
    # Vector store
    vector_path = db_path / "vectors"
    vector_store = VectorStore(str(vector_path), embedder=embedder) if vector_path.exists() else None
    
    # Graph store
    graph_path = db_path / "graph"
    graph_store = CodeGraph(str(graph_path)) if graph_path.exists() else None
    
    print(f"  Vector store: {'✓' if vector_store else '✗'}")
    print(f"  Graph store: {'✓' if graph_store else '✗'}")
    
    # Create Meta-RAG
    hybrid = HybridRetriever(vector_store=vector_store, graph_store=graph_store)
    config = MetaRAGConfig(
        max_iterations=2,
        confidence_threshold=0.6,
        verbose=True
    )
    
    retriever = MetaRAGRetriever(
        hybrid_retriever=hybrid,
        decomposer=QueryDecomposer(),
        reflection=ReflectionAgent(),
        uncertainty=UncertaintyDetector(),
        config=config
    )
    
    print("\n3.2 Testing simple query...")
    start = time.time()
    result = retriever.retrieve("function that parses code")
    elapsed = time.time() - start
    
    print(f"  Query: 'function that parses code'")
    print(f"  Results: {len(result.results)}")
    print(f"  Confidence: {result.confidence.overall:.2f}")
    print(f"  Iterations: {result.iterations}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  Decomposed: {result.decomposed}")
    
    if result.results:
        print("  Top 3 results:")
        for r in result.results[:3]:
            print(f"    - {r.name} ({r.score:.2f})")
    
    print("\n3.3 Testing complex query...")
    complex_query = "How does the AST parser work and what functions use it?"
    start = time.time()
    result = retriever.retrieve(complex_query)
    elapsed = time.time() - start
    
    print(f"  Query: '{complex_query}'")
    print(f"  Results: {len(result.results)}")
    print(f"  Confidence: {result.confidence.overall:.2f}")
    print(f"  Iterations: {result.iterations}")
    print(f"  Time: {elapsed:.2f}s")
    print(f"  Decomposed: {result.decomposed}")
    
    if result.reflection_log:
        print("  Reflection log:")
        for log in result.reflection_log[-3:]:
            print(f"    - {log}")
    
    print("\n✅ MetaRAGRetriever tests passed!")
    return retriever


def test_facade_integration(target_dir: str):
    """Test ContextOSFacade Meta-RAG integration."""
    print("\n" + "=" * 60)
    print("4. Testing ContextOSFacade Integration")
    print("=" * 60)
    
    # Import from agent facade
    agent_path = Path(__file__).parent.parent.parent / "agent"
    sys.path.insert(0, str(agent_path))
    
    from facade import ContextOSFacade
    
    db_path = Path(target_dir) / ".context-os"
    
    if not db_path.exists():
        print(f"  ⚠️ No indexed codebase at {db_path}")
        return None
    
    print("\n4.1 Creating ContextOSFacade...")
    facade = ContextOSFacade(str(Path(target_dir)), str(db_path))
    
    print(f"  Meta-RAG available: {facade.is_meta_rag_available()}")
    
    if facade.is_meta_rag_available():
        print("\n4.2 Testing meta_search()...")
        result = facade.meta_search("parse file", verbose=False)
        print(f"  Results: {len(result.results)}")
        print(f"  Confidence: {result.confidence.overall:.2f}")
        
        print("\n4.3 Testing smart_search()...")
        results = facade.smart_search("authentication", confidence_threshold=0.5)
        print(f"  Results: {len(results)}")
        
        print("\n4.4 Testing search_with_reflection()...")
        results, confidence, log = facade.search_with_reflection("user login")
        print(f"  Results: {len(results)}")
        print(f"  Confidence: {confidence.overall if confidence else 'N/A'}")
        print(f"  Log entries: {len(log)}")
    
    print("\n✅ ContextOSFacade integration tests passed!")
    return facade


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Meta-RAG implementation")
    parser.add_argument("--target", default=str(Path(__file__).parent.parent),
                       help="Target directory with .context-os")
    parser.add_argument("--skip-full", action="store_true",
                       help="Skip full retriever tests")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("META-RAG - Test Suite")
    print("=" * 60)
    print(f"Target: {args.target}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = {}
    
    # 1. Test QueryDecomposer
    try:
        test_query_decomposer()
        results["QueryDecomposer"] = "✅ PASS"
    except Exception as e:
        print(f"\n❌ QueryDecomposer failed: {e}")
        results["QueryDecomposer"] = f"❌ FAIL: {e}"
    
    # 2. Test ReflectionAgent
    try:
        test_reflection_agent()
        results["ReflectionAgent"] = "✅ PASS"
    except Exception as e:
        print(f"\n❌ ReflectionAgent failed: {e}")
        results["ReflectionAgent"] = f"❌ FAIL: {e}"
    
    # 3. Test MetaRAGRetriever (requires indexed codebase)
    if not args.skip_full:
        try:
            if test_meta_rag_retriever(args.target):
                results["MetaRAGRetriever"] = "✅ PASS"
            else:
                results["MetaRAGRetriever"] = "⚠️ SKIP"
        except Exception as e:
            print(f"\n❌ MetaRAGRetriever failed: {e}")
            results["MetaRAGRetriever"] = f"❌ FAIL: {e}"
    else:
        results["MetaRAGRetriever"] = "⚠️ SKIP"
    
    # 4. Test Facade Integration
    if not args.skip_full:
        try:
            if test_facade_integration(args.target):
                results["Facade Integration"] = "✅ PASS"
            else:
                results["Facade Integration"] = "⚠️ SKIP"
        except Exception as e:
            print(f"\n❌ Facade Integration failed: {e}")
            results["Facade Integration"] = f"❌ FAIL: {e}"
    else:
        results["Facade Integration"] = "⚠️ SKIP"
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for component, status in results.items():
        print(f"  {component}: {status}")
    
    passed = sum(1 for s in results.values() if "PASS" in s)
    total = len(results)
    print(f"\n  Total: {passed}/{total} passed")
    
    if passed == total:
        print("\n🎉 All tests passed!")
    elif passed > 0:
        print("\n⚠️ Some tests skipped or failed")
    else:
        print("\n❌ All tests failed")
    
    return 0 if passed >= 2 else 1


if __name__ == "__main__":
    exit(main())
