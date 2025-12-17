"""
Streaming utilities for Context OS.

Provides memory-efficient streaming for large codebase processing.
Enables processing of 10M+ LOC without loading everything into RAM.

Features:
- Batch iterators with back-pressure
- Streaming pipeline composition
- Memory-bounded processing
- Progress tracking
"""

from typing import (
    TypeVar, Iterator, Callable, List, Optional, 
    Generator, Any, Tuple
)
from dataclasses import dataclass
from pathlib import Path
import gc
import time

T = TypeVar('T')
U = TypeVar('U')


@dataclass
class BatchStats:
    """Statistics for batch processing."""
    total_items: int = 0
    processed_items: int = 0
    batches_processed: int = 0
    errors: int = 0
    start_time: float = 0
    
    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time if self.start_time else 0
    
    @property
    def items_per_second(self) -> float:
        if self.elapsed > 0:
            return self.processed_items / self.elapsed
        return 0
    
    @property
    def progress(self) -> float:
        if self.total_items > 0:
            return self.processed_items / self.total_items
        return 0


def batch_iterator(
    items: Iterator[T],
    batch_size: int = 100,
    gc_every: int = 5
) -> Generator[List[T], None, None]:
    """
    Yield items in fixed-size batches.
    
    Periodically runs garbage collection to free memory.
    
    Args:
        items: Source iterator
        batch_size: Items per batch
        gc_every: Run GC every N batches
        
    Yields:
        Lists of items
        
    Example:
        for batch in batch_iterator(parse_files(), batch_size=50):
            process_batch(batch)
    """
    batch = []
    batch_count = 0
    
    for item in items:
        batch.append(item)
        
        if len(batch) >= batch_size:
            yield batch
            batch = []
            batch_count += 1
            
            # Periodic GC
            if gc_every > 0 and batch_count % gc_every == 0:
                gc.collect()
    
    # Yield remaining items
    if batch:
        yield batch


def stream_with_progress(
    items: Iterator[T],
    total: Optional[int] = None,
    batch_size: int = 100,
    callback: Optional[Callable[[BatchStats], None]] = None
) -> Generator[T, None, BatchStats]:
    """
    Stream items with progress tracking.
    
    Args:
        items: Source iterator
        total: Total item count (if known)
        batch_size: Report progress every N items
        callback: Optional progress callback
        
    Yields:
        Individual items
        
    Returns:
        Final BatchStats
        
    Example:
        stats = None
        for item in stream_with_progress(files, total=1000):
            process(item)
    """
    stats = BatchStats(
        total_items=total or 0,
        start_time=time.time()
    )
    
    for item in items:
        yield item
        stats.processed_items += 1
        
        if stats.processed_items % batch_size == 0:
            if callback:
                callback(stats)
    
    return stats


class StreamingPipeline:
    """
    Composable streaming pipeline for large data processing.
    
    Allows chaining multiple processing stages while maintaining
    memory efficiency through lazy evaluation.
    
    Example:
        pipeline = StreamingPipeline()
        pipeline.add_stage("parse", lambda files: (parse(f) for f in files))
        pipeline.add_stage("embed", lambda nodes: (embed(n) for n in nodes))
        pipeline.add_stage("store", lambda embeddings: store.add_batch(embeddings))
        
        stats = pipeline.run(file_paths, batch_size=100)
    """
    
    def __init__(self, name: str = "pipeline"):
        self.name = name
        self._stages: List[Tuple[str, Callable]] = []
        self._stats = BatchStats()
    
    def add_stage(
        self, 
        name: str, 
        transform: Callable[[Iterator[Any]], Iterator[Any]]
    ) -> "StreamingPipeline":
        """
        Add a processing stage.
        
        Args:
            name: Stage name for logging
            transform: Function that transforms iterator to iterator
            
        Returns:
            Self for chaining
        """
        self._stages.append((name, transform))
        return self
    
    def run(
        self,
        source: Iterator[T],
        batch_size: int = 100,
        show_progress: bool = True,
        gc_every: int = 10
    ) -> BatchStats:
        """
        Run the pipeline.
        
        Args:
            source: Source iterator
            batch_size: Batch size for processing
            show_progress: Print progress
            gc_every: Run GC every N batches
            
        Returns:
            Processing statistics
        """
        self._stats = BatchStats(start_time=time.time())
        
        # Build pipeline
        current = source
        for stage_name, transform in self._stages:
            current = transform(current)
        
        # Process in batches
        batch_count = 0
        for batch in batch_iterator(current, batch_size, gc_every):
            # Drain batch (force evaluation)
            results = list(batch)
            self._stats.processed_items += len(results)
            self._stats.batches_processed += 1
            batch_count += 1
            
            if show_progress and batch_count % 10 == 0:
                print(f"[{self.name}] Processed {self._stats.processed_items} items "
                      f"({self._stats.items_per_second:.1f}/s)")
            
            # Clean up
            del results
        
        if show_progress:
            print(f"[{self.name}] Complete: {self._stats.processed_items} items "
                  f"in {self._stats.elapsed:.1f}s")
        
        return self._stats


def streaming_map(
    items: Iterator[T],
    func: Callable[[T], U],
    batch_size: int = 100
) -> Generator[U, None, None]:
    """
    Map function over items with batched processing.
    
    More memory-efficient than list(map(...)).
    
    Args:
        items: Source items
        func: Transformation function
        batch_size: Process in batches
        
    Yields:
        Transformed items
    """
    for batch in batch_iterator(items, batch_size):
        for item in batch:
            yield func(item)


def streaming_filter(
    items: Iterator[T],
    predicate: Callable[[T], bool]
) -> Generator[T, None, None]:
    """
    Filter items lazily.
    
    Args:
        items: Source items
        predicate: Filter function
        
    Yields:
        Items passing predicate
    """
    for item in items:
        if predicate(item):
            yield item


def streaming_flatten(
    nested: Iterator[Iterator[T]]
) -> Generator[T, None, None]:
    """
    Flatten nested iterators.
    
    Args:
        nested: Iterator of iterators
        
    Yields:
        Flattened items
    """
    for inner in nested:
        yield from inner


def chunked_file_reader(
    file_path: str,
    chunk_size: int = 8192
) -> Generator[str, None, None]:
    """
    Read file in chunks to avoid loading large files into memory.
    
    Args:
        file_path: Path to file
        chunk_size: Bytes per chunk
        
    Yields:
        File chunks
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def stream_directory_files(
    directory: str,
    extensions: Optional[List[str]] = None,
    exclude_dirs: Optional[List[str]] = None
) -> Generator[Path, None, None]:
    """
    Stream file paths from directory without building full list.
    
    Args:
        directory: Root directory
        extensions: File extensions to include (e.g., ['.py', '.js'])
        exclude_dirs: Directory names to skip
        
    Yields:
        File paths
    """
    exclude_dirs = set(exclude_dirs or ['.git', '__pycache__', 'node_modules', '.venv', 'venv'])
    extensions = set(extensions or [])
    
    root = Path(directory)
    
    def should_include(path: Path) -> bool:
        if not extensions:
            return True
        return path.suffix.lower() in extensions
    
    def walk(dir_path: Path) -> Generator[Path, None, None]:
        try:
            for entry in dir_path.iterdir():
                if entry.is_dir():
                    if entry.name not in exclude_dirs:
                        yield from walk(entry)
                elif entry.is_file():
                    if should_include(entry):
                        yield entry
        except PermissionError:
            pass
    
    yield from walk(root)


class MemoryBoundedBuffer:
    """
    Buffer that limits memory usage.
    
    Automatically flushes when size exceeds threshold.
    """
    
    def __init__(
        self,
        max_size: int = 10000,
        flush_callback: Optional[Callable[[List[Any]], None]] = None
    ):
        """
        Args:
            max_size: Maximum items before auto-flush
            flush_callback: Called when buffer flushes
        """
        self.max_size = max_size
        self._buffer: List[Any] = []
        self._flush_callback = flush_callback
        self._total_flushed = 0
    
    def add(self, item: Any):
        """Add item to buffer."""
        self._buffer.append(item)
        if len(self._buffer) >= self.max_size:
            self.flush()
    
    def add_many(self, items: List[Any]):
        """Add multiple items."""
        for item in items:
            self.add(item)
    
    def flush(self) -> List[Any]:
        """Flush buffer and return contents."""
        if not self._buffer:
            return []
        
        items = self._buffer
        self._buffer = []
        self._total_flushed += len(items)
        
        if self._flush_callback:
            self._flush_callback(items)
        
        gc.collect()
        return items
    
    def __len__(self) -> int:
        return len(self._buffer)
    
    @property
    def total_processed(self) -> int:
        return self._total_flushed + len(self._buffer)
