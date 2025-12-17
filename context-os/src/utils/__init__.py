"""
Utils module for Context OS.

Provides utility functions and classes for large-scale processing.
"""

from .streaming import (
    batch_iterator,
    stream_with_progress,
    StreamingPipeline,
    streaming_map,
    streaming_filter,
    streaming_flatten,
    chunked_file_reader,
    stream_directory_files,
    MemoryBoundedBuffer,
    BatchStats,
)

__all__ = [
    "batch_iterator",
    "stream_with_progress",
    "StreamingPipeline",
    "streaming_map",
    "streaming_filter", 
    "streaming_flatten",
    "chunked_file_reader",
    "stream_directory_files",
    "MemoryBoundedBuffer",
    "BatchStats",
]
