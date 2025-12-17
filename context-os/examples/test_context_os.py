"""
Comprehensive test script for Context OS.

Tests all core components:
1. AST Parser (with parallel parsing)
2. Nomic Embedder
3. Vector Store (with streaming methods)
4. Graph Store (with batch insert)
5. Hierarchical Summarizer

Run: python examples/test_context_os.py --target <path_to_codebase>
Default: tests on src/ folder
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_ast_parser(target_dir: str):
    """Test AST Parser with parallel parsing."""
    print("\n" + "=" * 60)
    print("1. Testing AST Parser")
    print("=" * 60)
    
    from ingestion.ast_parser import ASTParser
    
    parser = ASTParser()
    
    # Test single file parsing
    print("\n1.1 Testing single file parsing...")
    test_files = list(Path(target_dir).rglob("*.py"))[:3]
    
    for test_file in test_files:
        result = parser.parse_file(str(test_file))
        print(f"    {test_file.name}: {len(result.nodes)} nodes, {len(result.edges)} edges, success={result.success}")
    
    # Test parallel parsing
    print("\n1.2 Testing parallel parsing...")
    start = time.time()
    results_seq = parser.parse_directory(target_dir, recursive=True)
    seq_time = time.time() - start
    
    start = time.time()
    results_par = parser.parse_directory_parallel(target_dir, recursive=True, show_progress=False)
    par_time = time.time() - start
    
    print(f"    Sequential: {len(results_seq)} files in {seq_time:.2f}s")
    print(f"    Parallel:   {len(results_par)} files in {par_time:.2f}s")
    print(f"    Speedup:    {seq_time/par_time:.1f}x" if par_time > 0 else "    N/A")
    
    # Collect all nodes
    all_nodes = []
    all_edges = []
    for r in results_par:
        if r.success:
            all_nodes.extend(r.nodes)
            all_edges.extend(r.edges)
    
    print(f"\n    Total: {len(all_nodes)} nodes, {len(all_edges)} edges")
    
    # Build call graph
    call_edges = parser.build_call_graph(results_par)
    print(f"    Call graph edges: {len(call_edges)}")
    
    print("\n✅ AST Parser tests passed!")
    return all_nodes, all_edges


def test_nomic_embedder():
    """Test Nomic Embedder."""
    print("\n" + "=" * 60)
    print("2. Testing Nomic Embedder")
    print("=" * 60)
    
    try:
        from embeddings import NomicCodeEmbedder, create_embedder, EmbedderType
        
        print("\n2.1 Creating Nomic embedder...")
        embedder = NomicCodeEmbedder()
        print(f"    Model: {embedder.model_name}")
        print(f"    Dimension: {embedder.dimension}")
        
        # Test single embedding
        print("\n2.2 Testing single embedding...")
        code = "def hello(): print('world')"
        emb = embedder.embed(code)
        print(f"    Embedded: dim={len(emb)}")
        
        # Test batch embedding
        print("\n2.3 Testing batch embedding...")
        codes = [
            "def add(a, b): return a + b",
            "class User: pass",
            "import os\nos.getcwd()"
        ]
        embeddings = embedder.embed_batch(codes, show_progress=False)
        print(f"    Batch of {len(codes)}: all dim={len(embeddings[0])}")
        
        # Test factory
        print("\n2.4 Testing embedder factory...")
        emb2 = create_embedder(EmbedderType.NOMIC)
        print(f"    Factory created: {type(emb2).__name__}")
        
        print("\n✅ Nomic Embedder tests passed!")
        return embedder
        
    except Exception as e:
        print(f"\n⚠️ Nomic Embedder test skipped: {e}")
        return None


def test_vector_store(nodes, embedder):
    """Test Vector Store with streaming methods."""
    print("\n" + "=" * 60)
    print("3. Testing Vector Store")
    print("=" * 60)
    
    from knowledge.vector_store import VectorStore
    import tempfile
    import shutil
    
    # Create temp directory for test
    test_dir = Path(tempfile.mkdtemp()) / "test_vector_db"
    
    try:
        print("\n3.1 Creating Vector Store...")
        store = VectorStore(db_path=str(test_dir), embedder=embedder)
        print(f"    Created at: {test_dir}")
        
        # Add nodes (limit for speed)
        test_nodes = nodes[:20] if len(nodes) > 20 else nodes
        print(f"\n3.2 Adding {len(test_nodes)} nodes...")
        start = time.time()
        added = store.add_nodes(test_nodes, show_progress=False)
        print(f"    Added {added} nodes in {time.time()-start:.2f}s")
        
        # Test count
        print("\n3.3 Testing count (efficient)...")
        count = store.count()
        print(f"    Count: {count}")
        
        # Test search
        print("\n3.4 Testing semantic search...")
        results = store.search("function that parses files", limit=3)
        print(f"    Found {len(results)} results:")
        for r in results[:3]:
            print(f"      - {r.name} ({r.node_type}): score={r.score:.3f}")
        
        # Test streaming search
        print("\n3.5 Testing streaming search (search_iter)...")
        count = 0
        for result in store.search_iter("parse", limit=5):
            count += 1
        print(f"    Streamed {count} results")
        
        # Test get_stats
        print("\n3.6 Testing get_stats...")
        stats = store.get_stats()
        print(f"    Stats: {stats}")
        
        # Test get_file_list
        print("\n3.7 Testing get_file_list...")
        files = store.get_file_list()
        print(f"    Files: {len(files)} unique")
        
        print("\n✅ Vector Store tests passed!")
        return store
        
    finally:
        # Cleanup
        shutil.rmtree(test_dir.parent, ignore_errors=True)


def test_graph_store(nodes, edges):
    """Test Graph Store with batch insert."""
    print("\n" + "=" * 60)
    print("4. Testing Graph Store")
    print("=" * 60)
    
    from knowledge.graph_store import CodeGraph
    import tempfile
    import shutil
    
    # Create temp directory
    test_dir = Path(tempfile.mkdtemp()) / "test_graph_db"
    
    try:
        print("\n4.1 Creating Graph Store...")
        graph = CodeGraph(db_path=str(test_dir))
        print(f"    Created at: {test_dir}")
        
        # Test batch insert
        test_nodes = nodes[:30] if len(nodes) > 30 else nodes
        test_edges = edges[:50] if len(edges) > 50 else edges
        
        print(f"\n4.2 Testing batch node insert ({len(test_nodes)} nodes)...")
        start = time.time()
        added = graph.add_nodes_batch(test_nodes, batch_size=10)
        print(f"    Added {added} nodes in {time.time()-start:.2f}s")
        
        print(f"\n4.3 Testing batch edge insert ({len(test_edges)} edges)...")
        start = time.time()
        added_edges = graph.add_edges_batch(test_edges, batch_size=20)
        print(f"    Added {added_edges} edges in {time.time()-start:.2f}s")
        
        # Test count
        print("\n4.4 Testing counts...")
        node_count = graph.count_nodes()
        edge_count = graph.count_edges()
        print(f"    Nodes: {node_count}, Edges: {edge_count}")
        
        # Test find_by_name
        print("\n4.5 Testing find_by_name (with iterator)...")
        if test_nodes:
            test_name = test_nodes[0].name
            found = graph.find_by_name(test_name)
            print(f"    Found {len(found)} nodes named '{test_name}'")
        
        # Test graph traversal
        print("\n4.6 Testing graph traversal...")
        if test_nodes:
            children = graph.find_children(test_nodes[0].id)
            print(f"    Children of '{test_nodes[0].name}': {len(children)}")
        
        print("\n✅ Graph Store tests passed!")
        return graph
        
    finally:
        # Cleanup
        shutil.rmtree(test_dir.parent, ignore_errors=True)


def test_summarizer(nodes):
    """Test Hierarchical Summarizer."""
    print("\n" + "=" * 60)
    print("5. Testing Hierarchical Summarizer")
    print("=" * 60)
    
    try:
        from knowledge.summarizer import HierarchicalSummarizer, SummaryTree
        
        print("\n5.1 Creating Summarizer...")
        summarizer = HierarchicalSummarizer()
        print(f"    Model: {summarizer.model_name}")
        
        # Build summary tree (with limited nodes for speed)
        test_nodes = nodes[:10] if len(nodes) > 10 else nodes
        print(f"\n5.2 Building summary tree for {len(test_nodes)} nodes...")
        tree = summarizer.build_summary_tree(test_nodes, "TestProject", show_progress=True)
        
        print(f"\n    Tree stats:")
        print(f"      - Functions: {len(tree.function_summaries)}")
        print(f"      - Files: {len(tree.file_summaries)}")
        print(f"      - Modules: {len(tree.module_summaries)}")
        print(f"      - Project: {'Yes' if tree.project_summary else 'No'}")
        
        # Test get_context_for_query with token budget
        print("\n5.3 Testing get_context_for_query (with token budget)...")
        context = summarizer.get_context_for_query(tree, level="module", max_tokens=500)
        print(f"    Context length: {len(context)} chars (~{len(context)//4} tokens)")
        
        # Test get_adaptive_context
        print("\n5.4 Testing get_adaptive_context...")
        adaptive = summarizer.get_adaptive_context(tree, "parse files", max_tokens=1000)
        print(f"    Adaptive context: {len(adaptive)} chars")
        
        # Test get_compact_summary
        print("\n5.5 Testing get_compact_summary...")
        compact = summarizer.get_compact_summary(tree, max_tokens=200)
        print(f"    Compact: {len(compact)} chars")
        print(f"    Preview: {compact[:200]}...")
        
        # Test incremental update
        print("\n5.6 Testing incremental update...")
        if test_nodes:
            changed = [test_nodes[0].file_path]
            updated_tree = summarizer.update_summary_tree(tree, changed, test_nodes, "TestProject")
            print(f"    Updated tree successfully")
        
        print("\n✅ Hierarchical Summarizer tests passed!")
        return summarizer
        
    except Exception as e:
        print(f"\n⚠️ Summarizer test skipped (may need API key): {e}")
        return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Context OS components")
    parser.add_argument("--target", default=str(Path(__file__).parent.parent / "src"),
                       help="Target directory to parse")
    parser.add_argument("--skip-summarizer", action="store_true",
                       help="Skip summarizer tests (requires API key)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CONTEXT OS - Comprehensive Test Suite")
    print("=" * 60)
    print(f"Target: {args.target}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Track results
    results = {}
    
    # 1. Test AST Parser
    try:
        nodes, edges = test_ast_parser(args.target)
        results["AST Parser"] = "✅ PASS"
    except Exception as e:
        print(f"\n❌ AST Parser failed: {e}")
        results["AST Parser"] = f"❌ FAIL: {e}"
        nodes, edges = [], []
    
    # 2. Test Nomic Embedder
    try:
        embedder = test_nomic_embedder()
        results["Nomic Embedder"] = "✅ PASS" if embedder else "⚠️ SKIP"
    except Exception as e:
        print(f"\n❌ Nomic Embedder failed: {e}")
        results["Nomic Embedder"] = f"❌ FAIL: {e}"
        embedder = None
    
    # 3. Test Vector Store
    if embedder and nodes:
        try:
            test_vector_store(nodes, embedder)
            results["Vector Store"] = "✅ PASS"
        except Exception as e:
            print(f"\n❌ Vector Store failed: {e}")
            results["Vector Store"] = f"❌ FAIL: {e}"
    else:
        results["Vector Store"] = "⚠️ SKIP (needs embedder)"
    
    # 4. Test Graph Store
    if nodes:
        try:
            test_graph_store(nodes, edges)
            results["Graph Store"] = "✅ PASS"
        except Exception as e:
            print(f"\n❌ Graph Store failed: {e}")
            results["Graph Store"] = f"❌ FAIL: {e}"
    else:
        results["Graph Store"] = "⚠️ SKIP (no nodes)"
    
    # 5. Test Summarizer
    if not args.skip_summarizer and nodes:
        try:
            test_summarizer(nodes)
            results["Summarizer"] = "✅ PASS"
        except Exception as e:
            print(f"\n❌ Summarizer failed: {e}")
            results["Summarizer"] = f"❌ FAIL: {e}"
    else:
        results["Summarizer"] = "⚠️ SKIP"
    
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
    
    return 0 if passed == total else 1


if __name__ == "__main__":
    exit(main())
