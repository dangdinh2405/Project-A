"""
Test script for Smart Context Compiler.

Run: python examples/test_context_compiler.py
"""

import sys
import tempfile
import shutil
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_mock_environment():
    """Create mock nodes, cache, and index for testing."""
    from models import CodeNode, NodeType
    from knowledge import HierarchicalSummaryCache, HierarchicalIndex
    from embeddings import create_embedder, EmbedderType
    
    # Create temp directories
    cache_dir = tempfile.mkdtemp()
    index_dir = tempfile.mkdtemp()
    
    # Create mock nodes
    nodes = []
    files_data = [
        ("src/auth.py", [
            ("authenticate", NodeType.FUNCTION, "def authenticate(user, password): Verify user credentials using JWT"),
            ("generate_token", NodeType.FUNCTION, "def generate_token(user): Create JWT access token"),
            ("AuthManager", NodeType.CLASS, "class AuthManager: Manages authentication flow"),
        ]),
        ("src/database.py", [
            ("connect", NodeType.FUNCTION, "def connect(): Establish database connection"),
            ("query", NodeType.FUNCTION, "def query(sql): Execute SQL query"),
        ]),
        ("src/api.py", [
            ("get_user", NodeType.FUNCTION, "def get_user(id): Get user by ID from API"),
            ("create_user", NodeType.FUNCTION, "def create_user(data): Create new user"),
        ]),
    ]
    
    node_id = 0
    for file_path, items in files_data:
        for name, node_type, content in items:
            node_id += 1
            nodes.append(CodeNode(
                id=f"node_{node_id}",
                type=node_type,
                name=name,
                file_path=file_path,
                start_line=1,
                end_line=10,
                content=content,
                language="python",
                signature=f"def {name}(...)" if node_type == NodeType.FUNCTION else f"class {name}"
            ))
    
    # Create embedder
    embedder = create_embedder(EmbedderType.NOMIC)
    
    # Create and populate cache
    cache = HierarchicalSummaryCache(cache_dir)
    
    # Create and build index
    index = HierarchicalIndex(index_dir, embedder=embedder)
    index.build(nodes, show_progress=False)
    
    return nodes, cache, index, cache_dir, index_dir


def test_basic_compilation():
    """Test basic context compilation."""
    print("=" * 60)
    print("1. Testing Basic Context Compilation")
    print("=" * 60)
    
    from context import SmartContextCompiler, ContextBudget
    
    nodes, cache, index, cache_dir, index_dir = create_mock_environment()
    
    try:
        compiler = SmartContextCompiler(
            summary_cache=cache,
            hierarchical_index=index,
            project_name="TestProject"
        )
        
        print("\n   Compiling context for 'user authentication'...")
        
        context = compiler.compile(
            query="user authentication flow",
            budget=ContextBudget(total_tokens=4000)
        )
        
        print(f"\n   Results:")
        print(f"     Token count: {context.token_count}")
        print(f"     Modules: {context.modules_included}")
        print(f"     Files: {len(context.files_included)}")
        print(f"     Sources: {len(context.sources)}")
        print(f"     Truncated: {context.truncated}")
        
        print(f"\n   Context preview (first 500 chars):")
        print(f"   {context.content[:500]}...")
        
        assert context.token_count > 0
        assert len(context.sources) > 0
        
        print("\n✅ Basic compilation test passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(index_dir, ignore_errors=True)


def test_token_budget():
    """Test token budget constraints."""
    print("\n" + "=" * 60)
    print("2. Testing Token Budget Constraints")
    print("=" * 60)
    
    from context import SmartContextCompiler, ContextBudget
    
    nodes, cache, index, cache_dir, index_dir = create_mock_environment()
    
    try:
        compiler = SmartContextCompiler(
            summary_cache=cache,
            hierarchical_index=index,
            project_name="TestProject"
        )
        
        # Small budget
        small_budget = ContextBudget(
            total_tokens=1000,
            project_overview=200,
            relevant_modules=300,
            relevant_files=200,
            code_snippets=200,
            graph_context=0,
            reserved=100
        )
        
        print("\n   Compiling with small budget (1000 tokens)...")
        small_ctx = compiler.compile("authentication", budget=small_budget)
        
        print(f"     Token count: {small_ctx.token_count}")
        assert small_ctx.token_count <= 1000, f"Exceeded budget: {small_ctx.token_count}"
        
        # Large budget
        large_budget = ContextBudget(total_tokens=8000)
        
        print("\n   Compiling with large budget (8000 tokens)...")
        large_ctx = compiler.compile("authentication", budget=large_budget)
        
        print(f"     Token count: {large_ctx.token_count}")
        
        # Large should have more content
        assert large_ctx.token_count >= small_ctx.token_count
        
        print("\n✅ Token budget test passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(index_dir, ignore_errors=True)


def test_agent_specific():
    """Test agent-specific context compilation."""
    print("\n" + "=" * 60)
    print("3. Testing Agent-Specific Compilation")
    print("=" * 60)
    
    from context import SmartContextCompiler
    
    nodes, cache, index, cache_dir, index_dir = create_mock_environment()
    
    try:
        compiler = SmartContextCompiler(
            summary_cache=cache,
            hierarchical_index=index,
            project_name="TestProject"
        )
        
        agents = ["pm", "architect", "engineer", "reviewer"]
        
        for agent in agents:
            print(f"\n   Compiling for {agent} agent...")
            ctx = compiler.compile_for_agent("user authentication", agent_type=agent)
            print(f"     Token count: {ctx.token_count}")
            print(f"     Sources: {len(ctx.sources)}")
        
        print("\n✅ Agent-specific compilation test passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(index_dir, ignore_errors=True)


def main():
    print("=" * 60)
    print("SMART CONTEXT COMPILER TEST")
    print("=" * 60)
    
    results = {}
    
    tests = [
        ("Basic Compilation", test_basic_compilation),
        ("Token Budget", test_token_budget),
        ("Agent-Specific", test_agent_specific),
    ]
    
    for name, test_fn in tests:
        try:
            if test_fn():
                results[name] = "✅ PASS"
            else:
                results[name] = "❌ FAIL"
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            results[name] = f"❌ FAIL: {e}"
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for test, status in results.items():
        print(f"  {test}: {status}")
    
    passed = sum(1 for s in results.values() if "PASS" in s)
    print(f"\n  Total: {passed}/{len(results)} passed")
    
    if passed == len(results):
        print("\n🎉 All context compiler tests passed!")
    
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    exit(main())
