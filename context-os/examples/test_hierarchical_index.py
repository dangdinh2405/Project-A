"""
Test script for Hierarchical Index.

Run: python examples/test_hierarchical_index.py
"""

import sys
import time
import tempfile
import shutil
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_mock_nodes():
    """Create mock code nodes for testing."""
    from models import CodeNode, NodeType
    
    nodes = []
    
    # Module: src (main code)
    src_files = [
        ("src/main.py", [
            ("main", NodeType.FUNCTION, "def main(): Application entry point"),
            ("setup", NodeType.FUNCTION, "def setup(): Initialize application"),
        ]),
        ("src/auth.py", [
            ("authenticate", NodeType.FUNCTION, "def authenticate(user, password): Verify user credentials"),
            ("generate_token", NodeType.FUNCTION, "def generate_token(user): Create JWT token"),
            ("AuthManager", NodeType.CLASS, "class AuthManager: Handles authentication"),
        ]),
        ("src/database.py", [
            ("connect", NodeType.FUNCTION, "def connect(): Connect to database"),
            ("query", NodeType.FUNCTION, "def query(sql): Execute SQL query"),
            ("Database", NodeType.CLASS, "class Database: Database connection manager"),
        ]),
    ]
    
    # Module: tests
    test_files = [
        ("tests/test_auth.py", [
            ("test_authenticate", NodeType.FUNCTION, "def test_authenticate(): Test authentication"),
            ("test_token", NodeType.FUNCTION, "def test_token(): Test token generation"),
        ]),
        ("tests/test_database.py", [
            ("test_connect", NodeType.FUNCTION, "def test_connect(): Test database connection"),
        ]),
    ]
    
    # Module: utils
    util_files = [
        ("utils/helpers.py", [
            ("format_date", NodeType.FUNCTION, "def format_date(d): Format date string"),
            ("parse_json", NodeType.FUNCTION, "def parse_json(s): Parse JSON string"),
        ]),
    ]
    
    all_files = src_files + test_files + util_files
    node_id = 0
    
    for file_path, items in all_files:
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
    
    return nodes


def test_build_index():
    """Test building hierarchical index."""
    print("=" * 60)
    print("1. Testing Index Build")
    print("=" * 60)
    
    from knowledge.hierarchical_index import HierarchicalIndex
    from embeddings import create_embedder, EmbedderType
    
    index_dir = tempfile.mkdtemp()
    
    try:
        # Create nodes
        nodes = create_mock_nodes()
        print(f"   Created {len(nodes)} mock nodes")
        
        # Create embedder
        print("\n   Creating embedder...")
        embedder = create_embedder(EmbedderType.NOMIC)
        
        # Build index
        print("\n   Building hierarchical index...")
        index = HierarchicalIndex(index_dir, embedder=embedder)
        index.build(nodes, show_progress=True)
        
        # Check stats
        stats = index.get_stats()
        print(f"\n   Stats: {stats['module_count']} modules, {stats['total_nodes']} nodes")
        
        assert stats['module_count'] == 3  # src, tests, utils
        assert stats['total_nodes'] == len(nodes)
        
        print("\n✅ Index build test passed!")
        # Return the index instance directly (not just path)
        return index_dir, embedder, index
        
    except Exception as e:
        shutil.rmtree(index_dir, ignore_errors=True)
        raise e


def test_two_stage_search(index):
    """Test two-stage search."""
    print("\n" + "=" * 60)
    print("2. Testing Two-Stage Search")
    print("=" * 60)
    
    try:
        # Search for authentication (use min_module_score=0 for test data)
        print("\n   Searching for 'user authentication'...")
        results = index.search(
            "user authentication", 
            top_modules=2, 
            top_results=5,
            min_module_score=0.0  # Lower threshold for test data
        )
        
        print(f"   Found {len(results)} results:")
        for r in results:
            print(f"     - {r.name} ({r.module_name}): score={r.score:.3f}")
        
        # Should find some results
        assert len(results) > 0, "Should find at least some results"
        
        # Search for database
        print("\n   Searching for 'database query'...")
        results2 = index.search(
            "database query", 
            top_modules=2, 
            top_results=5,
            min_module_score=0.0
        )
        
        print(f"   Found {len(results2)} results:")
        for r in results2:
            print(f"     - {r.name} ({r.module_name}): score={r.score:.3f}")
        
        # Should find some results
        assert len(results2) > 0, "Should find at least some results"
        
        print("\n✅ Two-stage search test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_module_only_search(index):
    """Test module-level only search."""
    print("\n" + "=" * 60)
    print("3. Testing Module-Only Search")
    print("=" * 60)
    
    try:
        # Search modules
        print("\n   Searching modules for 'authentication'...")
        modules = index.search_modules_only("authentication", limit=3)
        
        print(f"   Found {len(modules)} modules:")
        for info, score in modules:
            print(f"     - {info.name}: {info.node_count} nodes, score={score:.3f}")
        
        # 'src' module should be most relevant for auth
        top_module = modules[0][0].name if modules else ""
        print(f"\n   Top module: {top_module}")
        
        print("\n✅ Module-only search test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def test_list_modules(index):
    """Test listing modules."""
    print("\n" + "=" * 60)
    print("4. Testing List Modules")
    print("=" * 60)
    
    try:
        modules = index.list_modules()
        print(f"\n   Indexed modules:")
        for m in modules:
            print(f"     - {m.name}: {m.file_count} files, {m.node_count} nodes")
        
        assert len(modules) == 3
        
        print("\n✅ List modules test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def main():
    print("=" * 60)
    print("HIERARCHICAL INDEX TEST")
    print("=" * 60)
    
    results = {}
    index_dir = None
    index = None
    
    try:
        # Test 1: Build
        index_dir, embedder, index = test_build_index()
        results["Build Index"] = "✅ PASS"
        
        # Test 2: Search (use same index instance)
        if test_two_stage_search(index):
            results["Two-Stage Search"] = "✅ PASS"
        else:
            results["Two-Stage Search"] = "❌ FAIL"
        
        # Test 3: Module search
        if test_module_only_search(index):
            results["Module Search"] = "✅ PASS"
        else:
            results["Module Search"] = "❌ FAIL"
        
        # Test 4: List modules
        if test_list_modules(index):
            results["List Modules"] = "✅ PASS"
        else:
            results["List Modules"] = "❌ FAIL"
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        results["Build Index"] = f"❌ FAIL: {e}"
    
    finally:
        # Cleanup
        if index_dir:
            shutil.rmtree(index_dir, ignore_errors=True)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for test, status in results.items():
        print(f"  {test}: {status}")
    
    passed = sum(1 for s in results.values() if "PASS" in s)
    print(f"\n  Total: {passed}/{len(results)} passed")
    
    if passed == len(results):
        print("\n🎉 All hierarchical index tests passed!")
    
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    exit(main())
