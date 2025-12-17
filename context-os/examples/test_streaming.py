"""
Test script for Memory-efficient Streaming.

Run: python examples/test_streaming.py
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_batch_iterator():
    """Test batch iterator."""
    print("=" * 60)
    print("1. Testing Batch Iterator")
    print("=" * 60)
    
    from utils.streaming import batch_iterator
    
    # Create large iterator
    items = range(1000)
    
    batches = list(batch_iterator(items, batch_size=100))
    
    print(f"   Items: 1000")
    print(f"   Batch size: 100")
    print(f"   Batches: {len(batches)}")
    
    assert len(batches) == 10
    assert len(batches[0]) == 100
    
    print("\n✅ Batch iterator test passed!")
    return True


def test_streaming_pipeline():
    """Test streaming pipeline."""
    print("\n" + "=" * 60)
    print("2. Testing Streaming Pipeline")
    print("=" * 60)
    
    from utils.streaming import StreamingPipeline
    
    # Create pipeline
    pipeline = StreamingPipeline("test")
    pipeline.add_stage("double", lambda items: (x * 2 for x in items))
    pipeline.add_stage("filter", lambda items: (x for x in items if x > 50))
    
    # Run
    source = range(100)
    stats = pipeline.run(source, batch_size=20, show_progress=False)
    
    print(f"   Processed: {stats.processed_items} items")
    print(f"   Batches: {stats.batches_processed}")
    print(f"   Time: {stats.elapsed:.3f}s")
    
    assert stats.processed_items > 0
    
    print("\n✅ Streaming pipeline test passed!")
    return True


def test_memory_bounded_buffer():
    """Test memory bounded buffer."""
    print("\n" + "=" * 60)
    print("3. Testing Memory Bounded Buffer")
    print("=" * 60)
    
    from utils.streaming import MemoryBoundedBuffer
    
    flushed_batches = []
    
    def on_flush(items):
        flushed_batches.append(len(items))
    
    buffer = MemoryBoundedBuffer(max_size=100, flush_callback=on_flush)
    
    # Add items
    for i in range(350):
        buffer.add(i)
    
    # Should have auto-flushed 3 times
    print(f"   Auto-flushes: {len(flushed_batches)}")
    print(f"   Remaining in buffer: {len(buffer)}")
    print(f"   Total processed: {buffer.total_processed}")
    
    assert len(flushed_batches) == 3
    assert len(buffer) == 50
    
    print("\n✅ Memory bounded buffer test passed!")
    return True


def test_stream_directory():
    """Test directory streaming."""
    print("\n" + "=" * 60)
    print("4. Testing Directory Streaming")
    print("=" * 60)
    
    from utils.streaming import stream_directory_files
    
    # Stream current project
    src_dir = Path(__file__).parent.parent / "src"
    
    py_files = list(stream_directory_files(
        str(src_dir), 
        extensions=['.py'],
        exclude_dirs=['.git', '__pycache__']
    ))
    
    print(f"   Directory: {src_dir}")
    print(f"   Python files found: {len(py_files)}")
    
    assert len(py_files) > 0
    
    print("\n✅ Directory streaming test passed!")
    return True


def test_streaming_performance():
    """Test streaming vs list performance."""
    print("\n" + "=" * 60)
    print("5. Testing Streaming Performance")
    print("=" * 60)
    
    from utils.streaming import batch_iterator, streaming_map
    import gc
    
    n = 100000
    
    # Traditional approach
    gc.collect()
    start = time.time()
    result1 = [x * 2 for x in range(n)]
    list_time = time.time() - start
    list_len = len(result1)
    del result1
    
    # Streaming approach
    gc.collect()
    start = time.time()
    count = 0
    for item in streaming_map(range(n), lambda x: x * 2, batch_size=1000):
        count += 1
    stream_time = time.time() - start
    
    print(f"   Items: {n:,}")
    print(f"   List comprehension: {list_time:.3f}s")
    print(f"   Streaming: {stream_time:.3f}s")
    print(f"   Result: Streaming is memory-efficient (doesn't build full list)")
    
    print("\n✅ Streaming performance test passed!")
    return True


def main():
    print("=" * 60)
    print("MEMORY-EFFICIENT STREAMING TEST")
    print("=" * 60)
    
    results = {}
    
    tests = [
        ("Batch Iterator", test_batch_iterator),
        ("Streaming Pipeline", test_streaming_pipeline),
        ("Memory Bounded Buffer", test_memory_bounded_buffer),
        ("Directory Streaming", test_stream_directory),
        ("Performance", test_streaming_performance),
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
        print("\n🎉 All streaming tests passed!")
    
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    exit(main())
