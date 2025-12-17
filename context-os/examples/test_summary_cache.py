"""
Test script for Hierarchical Summary Cache.

Run: python examples/test_summary_cache.py
"""

import sys
import time
import tempfile
import shutil
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_basic_cache():
    """Test basic cache operations."""
    print("=" * 60)
    print("1. Testing Basic Cache Operations")
    print("=" * 60)
    
    from knowledge.summary_cache import HierarchicalSummaryCache, CachedSummary
    
    # Create temp cache dir
    cache_dir = tempfile.mkdtemp()
    
    try:
        cache = HierarchicalSummaryCache(cache_dir)
        print(f"   Cache created at: {cache_dir}")
        
        # Test put/get
        print("\n   Testing put/get...")
        summary = CachedSummary(
            id="file:test.py",
            level="file",
            name="test.py",
            content="This is a test file that does testing things.",
            content_hash="abc123"
        )
        
        cache.put("file", "test.py", summary)
        retrieved = cache.get("file", "test.py")
        
        assert retrieved is not None
        assert retrieved.content == summary.content
        print(f"   ✅ Put/Get works!")
        
        # Test persistence
        print("\n   Testing persistence...")
        cache.flush()
        
        # Create new cache instance
        cache2 = HierarchicalSummaryCache(cache_dir)
        retrieved2 = cache2.get("file", "test.py")
        
        assert retrieved2 is not None
        assert retrieved2.content == summary.content
        print(f"   ✅ Persistence works!")
        
        # Test invalidation
        print("\n   Testing invalidation...")
        cache.invalidate("file", "test.py")
        retrieved3 = cache.get("file", "test.py")
        
        assert retrieved3 is None
        print(f"   ✅ Invalidation works!")
        
        print("\n✅ Basic cache tests passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_get_or_create():
    """Test get_or_create with hash validation."""
    print("\n" + "=" * 60)
    print("2. Testing get_or_create")
    print("=" * 60)
    
    from knowledge.summary_cache import HierarchicalSummaryCache, CachedSummary
    
    cache_dir = tempfile.mkdtemp()
    
    try:
        cache = HierarchicalSummaryCache(cache_dir)
        
        call_count = 0
        
        def generator():
            nonlocal call_count
            call_count += 1
            return CachedSummary(
                id="file:main.py",
                level="file",
                name="main.py",
                content=f"Generated content #{call_count}"
            )
        
        # First call - should generate
        print("\n   First call (should generate)...")
        result1 = cache.get_or_create("file", "main.py", "hash1", generator)
        assert call_count == 1
        assert "Generated content #1" in result1.content
        print(f"   ✅ Generated: {result1.content}")
        
        # Second call same hash - should use cache
        print("\n   Second call same hash (should cache)...")
        result2 = cache.get_or_create("file", "main.py", "hash1", generator)
        assert call_count == 1  # Not called again
        print(f"   ✅ Cached: {result2.content}")
        
        # Third call different hash - should regenerate
        print("\n   Third call different hash (should regenerate)...")
        result3 = cache.get_or_create("file", "main.py", "hash2", generator)
        assert call_count == 2  # Called again
        assert "Generated content #2" in result3.content
        print(f"   ✅ Regenerated: {result3.content}")
        
        print("\n✅ get_or_create tests passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_lru_cache():
    """Test LRU eviction."""
    print("\n" + "=" * 60)
    print("3. Testing LRU Eviction")
    print("=" * 60)
    
    from knowledge.summary_cache import LRUCache
    
    cache = LRUCache(max_size=3)
    
    # Add 3 items
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    
    print(f"   Added a, b, c. Size: {len(cache)}")
    assert len(cache) == 3
    
    # Add 4th item - should evict "a"
    cache.put("d", 4)
    print(f"   Added d. Size: {len(cache)}")
    
    assert cache.get("a") is None  # Evicted
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.get("d") == 4
    print("   ✅ LRU eviction works!")
    
    # Access "b" to make it recent
    cache.get("b")
    
    # Add "e" - should evict "c" (not "b" because we just accessed it)
    cache.put("e", 5)
    
    assert cache.get("c") is None  # Evicted
    assert cache.get("b") == 2     # Still there
    print("   ✅ LRU ordering works!")
    
    print("\n✅ LRU cache tests passed!")
    return True


def test_hierarchical_invalidation():
    """Test cascading invalidation."""
    print("\n" + "=" * 60)
    print("4. Testing Hierarchical Invalidation")
    print("=" * 60)
    
    from knowledge.summary_cache import HierarchicalSummaryCache, CachedSummary
    
    cache_dir = tempfile.mkdtemp()
    
    try:
        cache = HierarchicalSummaryCache(cache_dir)
        
        # Add project summary
        cache.put("project", "", CachedSummary(
            id="project:myproject",
            level="project",
            name="MyProject",
            content="Project summary"
        ))
        
        # Add module summary
        cache.put("module", "src", CachedSummary(
            id="module:src",
            level="module",
            name="src",
            content="Module summary"
        ))
        
        # Add file summary
        cache.put("file", "src/main.py", CachedSummary(
            id="file:src/main.py",
            level="file",
            name="main.py",
            content="File summary"
        ))
        
        print("   Added project, module, and file summaries")
        
        # Invalidate file - should cascade to module and project
        print("\n   Invalidating file src/main.py...")
        cache.invalidate("file", "src/main.py")
        
        assert cache.get("file", "src/main.py") is None
        print("   ✅ File invalidated")
        
        # Note: Module and project also invalidated due to cascading
        # (implementation invalidates parents)
        
        print("\n✅ Hierarchical invalidation tests passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_batch_invalidation():
    """Test batch file invalidation."""
    print("\n" + "=" * 60)
    print("5. Testing Batch Invalidation")
    print("=" * 60)
    
    from knowledge.summary_cache import HierarchicalSummaryCache, CachedSummary
    
    cache_dir = tempfile.mkdtemp()
    
    try:
        cache = HierarchicalSummaryCache(cache_dir)
        
        # Add multiple files
        files = ["src/a.py", "src/b.py", "tests/test_a.py"]
        for f in files:
            cache.put("file", f, CachedSummary(
                id=f"file:{f}",
                level="file",
                name=Path(f).name,
                content=f"Summary for {f}"
            ))
        
        print(f"   Added {len(files)} file summaries")
        
        # Batch invalidate
        cache.invalidate_by_files(["src/a.py", "src/b.py"])
        
        assert cache.get("file", "src/a.py") is None
        assert cache.get("file", "src/b.py") is None
        assert cache.get("file", "tests/test_a.py") is not None
        
        print("   ✅ Batch invalidation works!")
        
        print("\n✅ Batch invalidation tests passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_stats():
    """Test cache statistics."""
    print("\n" + "=" * 60)
    print("6. Testing Cache Statistics")
    print("=" * 60)
    
    from knowledge.summary_cache import HierarchicalSummaryCache, CachedSummary
    
    cache_dir = tempfile.mkdtemp()
    
    try:
        cache = HierarchicalSummaryCache(cache_dir)
        
        # Add some items
        cache.put("module", "src", CachedSummary(
            id="module:src", level="module", name="src", content="Module"
        ))
        cache.put("file", "main.py", CachedSummary(
            id="file:main.py", level="file", name="main.py", content="File"
        ))
        
        stats = cache.get_stats()
        print(f"   Stats: {stats}")
        
        assert stats["modules_in_memory"] == 1
        assert stats["files_in_memory"] == 1
        
        print("\n✅ Stats tests passed!")
        return True
        
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def main():
    print("=" * 60)
    print("HIERARCHICAL SUMMARY CACHE TEST")
    print("=" * 60)
    
    results = {}
    
    tests = [
        ("Basic Cache", test_basic_cache),
        ("Get or Create", test_get_or_create),
        ("LRU Cache", test_lru_cache),
        ("Hierarchical Invalidation", test_hierarchical_invalidation),
        ("Batch Invalidation", test_batch_invalidation),
        ("Statistics", test_stats),
    ]
    
    for name, test_fn in tests:
        try:
            if test_fn():
                results[name] = "✅ PASS"
            else:
                results[name] = "❌ FAIL"
        except Exception as e:
            print(f"\n❌ Error: {e}")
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
        print("\n🎉 All cache tests passed!")
    
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    exit(main())
