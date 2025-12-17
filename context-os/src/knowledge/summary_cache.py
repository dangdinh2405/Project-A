"""
Hierarchical Summary Cache for Context OS.

Provides multi-level caching of code summaries for efficient retrieval
in large codebases (10M+ LOC).

Cache Levels:
1. Project (1 summary) - Always in memory
2. Module/Package (~100s) - In memory + disk
3. File (~1000s) - Disk with LRU memory cache
4. Function (~10000s) - On-demand, disk only
"""

import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Callable, Any
from dataclasses import dataclass, field, asdict
from collections import OrderedDict
import threading

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, NodeType


@dataclass
class CachedSummary:
    """A cached summary with metadata."""
    id: str
    level: str  # project, module, file, function
    name: str
    content: str
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Cache metadata
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    content_hash: str = ""  # Hash of source content for invalidation
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "CachedSummary":
        return cls(**data)


class LRUCache:
    """Simple LRU cache for memory management."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
    
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None
    
    def put(self, key: str, value: Any):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.max_size:
                    self._cache.popitem(last=False)
            self._cache[key] = value
    
    def remove(self, key: str):
        with self._lock:
            if key in self._cache:
                del self._cache[key]
    
    def clear(self):
        with self._lock:
            self._cache.clear()
    
    def __len__(self) -> int:
        return len(self._cache)


class HierarchicalSummaryCache:
    """
    Multi-level summary cache with persistence.
    
    Provides efficient caching for hierarchical code summaries:
    - Project level: Always in memory
    - Module level: In memory with disk persistence
    - File level: LRU cache with disk persistence
    - Function level: On-demand from disk
    
    Features:
    - Automatic invalidation when source changes
    - Lazy loading from disk
    - LRU eviction for memory efficiency
    - Thread-safe operations
    
    Example:
        cache = HierarchicalSummaryCache("./cache")
        
        # Get or create summary
        summary = cache.get_or_create(
            level="file",
            key="src/main.py",
            content_hash="abc123",
            generator=lambda: summarizer.summarize_file(...)
        )
        
        # Invalidate when file changes
        cache.invalidate("file", "src/main.py")
    """
    
    # Cache size limits
    MODULE_CACHE_SIZE = 500
    FILE_CACHE_SIZE = 2000
    FUNCTION_CACHE_SIZE = 5000
    
    def __init__(self, cache_dir: str = ".context-os/cache"):
        """
        Initialize the cache.
        
        Args:
            cache_dir: Directory for persistent cache storage
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory caches by level
        self._project_cache: Optional[CachedSummary] = None
        self._module_cache = LRUCache(self.MODULE_CACHE_SIZE)
        self._file_cache = LRUCache(self.FILE_CACHE_SIZE)
        self._function_cache = LRUCache(self.FUNCTION_CACHE_SIZE)
        
        # Track dirty state for persistence
        self._dirty_modules: Set[str] = set()
        self._dirty_files: Set[str] = set()
        
        # Load metadata
        self._metadata: Dict[str, Any] = self._load_metadata()
        
        # Load project and module caches on startup
        self._load_project_cache()
        self._load_module_caches()
    
    def _get_cache_path(self, level: str, key: str = "") -> Path:
        """Get file path for cached item."""
        if level == "project":
            return self.cache_dir / "project_summary.json"
        elif level == "module":
            safe_key = self._safe_filename(key)
            return self.cache_dir / "modules" / f"{safe_key}.json"
        elif level == "file":
            safe_key = self._safe_filename(key)
            return self.cache_dir / "files" / f"{safe_key}.json"
        elif level == "function":
            safe_key = self._safe_filename(key)
            return self.cache_dir / "functions" / f"{safe_key}.json"
        else:
            raise ValueError(f"Unknown cache level: {level}")
    
    def _safe_filename(self, key: str) -> str:
        """Convert key to safe filename."""
        # Use hash for long paths
        if len(key) > 100:
            return hashlib.md5(key.encode()).hexdigest()
        # Replace unsafe characters
        return key.replace("/", "_").replace("\\", "_").replace(":", "_")
    
    def _compute_hash(self, content: str) -> str:
        """Compute content hash for invalidation."""
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata."""
        meta_path = self.cache_dir / "cache_metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {"version": "1.0", "last_update": time.time()}
    
    def _save_metadata(self):
        """Save cache metadata."""
        self._metadata["last_update"] = time.time()
        meta_path = self.cache_dir / "cache_metadata.json"
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self._metadata, f, indent=2)
    
    def _load_project_cache(self):
        """Load project summary from disk."""
        path = self._get_cache_path("project")
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._project_cache = CachedSummary.from_dict(data)
            except Exception as e:
                print(f"[Cache] Failed to load project cache: {e}")
    
    def _load_module_caches(self):
        """Load all module summaries into memory."""
        modules_dir = self.cache_dir / "modules"
        if modules_dir.exists():
            for path in modules_dir.glob("*.json"):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        summary = CachedSummary.from_dict(data)
                        self._module_cache.put(summary.id, summary)
                except Exception as e:
                    print(f"[Cache] Failed to load module {path}: {e}")
    
    def get(self, level: str, key: str) -> Optional[CachedSummary]:
        """
        Get cached summary.
        
        Args:
            level: Cache level (project, module, file, function)
            key: Cache key (e.g., file path, module name)
            
        Returns:
            CachedSummary if found, None otherwise
        """
        if level == "project":
            return self._project_cache
        
        # Try memory cache first
        cache = self._get_cache_by_level(level)
        result = cache.get(key)
        
        if result is not None:
            return result
        
        # Try disk cache
        path = self._get_cache_path(level, key)
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    summary = CachedSummary.from_dict(data)
                    cache.put(key, summary)
                    return summary
            except:
                pass
        
        return None
    
    def put(self, level: str, key: str, summary: CachedSummary):
        """
        Store summary in cache.
        
        Args:
            level: Cache level
            key: Cache key
            summary: Summary to cache
        """
        summary.updated_at = time.time()
        
        if level == "project":
            self._project_cache = summary
            self._save_to_disk(level, key, summary)
        else:
            cache = self._get_cache_by_level(level)
            cache.put(key, summary)
            
            # Mark as dirty for batch persistence
            if level == "module":
                self._dirty_modules.add(key)
            elif level == "file":
                self._dirty_files.add(key)
            else:
                # Functions saved immediately (rarely accessed)
                self._save_to_disk(level, key, summary)
    
    def get_or_create(
        self,
        level: str,
        key: str,
        content_hash: str,
        generator: Callable[[], CachedSummary]
    ) -> CachedSummary:
        """
        Get cached summary or create new one.
        
        Automatically invalidates if content_hash changed.
        
        Args:
            level: Cache level
            key: Cache key
            content_hash: Hash of source content for freshness check
            generator: Function to create summary if not cached
            
        Returns:
            Cached or newly created summary
        """
        # Check cache
        cached = self.get(level, key)
        
        # Validate freshness
        if cached and cached.content_hash == content_hash:
            return cached
        
        # Generate new summary
        summary = generator()
        summary.content_hash = content_hash
        
        # Store in cache
        self.put(level, key, summary)
        
        return summary
    
    def invalidate(self, level: str, key: str):
        """
        Invalidate cached summary.
        
        Also invalidates parent summaries (e.g., file change invalidates module).
        
        Args:
            level: Cache level
            key: Cache key
        """
        if level == "project":
            self._project_cache = None
            path = self._get_cache_path("project")
            if path.exists():
                path.unlink()
        else:
            cache = self._get_cache_by_level(level)
            cache.remove(key)
            
            # Remove from disk
            path = self._get_cache_path(level, key)
            if path.exists():
                path.unlink()
        
        # Invalidate parent levels
        if level == "function":
            # Function change invalidates file
            file_path = key.rsplit("::", 1)[0] if "::" in key else ""
            if file_path:
                self.invalidate("file", file_path)
        elif level == "file":
            # File change invalidates module
            module_name = self._get_module_for_file(key)
            if module_name:
                self.invalidate("module", module_name)
                # Module change invalidates project
                self.invalidate("project", "")
    
    def invalidate_by_files(self, file_paths: List[str]):
        """
        Invalidate caches for multiple files.
        
        Efficiently batches parent invalidations.
        
        Args:
            file_paths: List of changed file paths
        """
        affected_modules = set()
        
        for file_path in file_paths:
            # Invalidate file cache
            self._file_cache.remove(file_path)
            path = self._get_cache_path("file", file_path)
            if path.exists():
                path.unlink()
            
            # Track affected module
            module_name = self._get_module_for_file(file_path)
            if module_name:
                affected_modules.add(module_name)
        
        # Invalidate affected modules
        for module_name in affected_modules:
            self._module_cache.remove(module_name)
            path = self._get_cache_path("module", module_name)
            if path.exists():
                path.unlink()
        
        # Invalidate project if any module changed
        if affected_modules:
            self._project_cache = None
            path = self._get_cache_path("project")
            if path.exists():
                path.unlink()
    
    def _get_module_for_file(self, file_path: str) -> str:
        """Extract module name from file path."""
        path = Path(file_path)
        # Use parent directory as module name
        if path.parent.name:
            return path.parent.name
        return "root"
    
    def _get_cache_by_level(self, level: str) -> LRUCache:
        """Get appropriate cache for level."""
        if level == "module":
            return self._module_cache
        elif level == "file":
            return self._file_cache
        elif level == "function":
            return self._function_cache
        else:
            raise ValueError(f"Unknown level: {level}")
    
    def _save_to_disk(self, level: str, key: str, summary: CachedSummary):
        """Save summary to disk."""
        path = self._get_cache_path(level, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(summary.to_dict(), f, indent=2)
    
    def flush(self):
        """
        Flush dirty caches to disk.
        
        Call periodically or before shutdown.
        """
        # Save dirty modules
        for key in self._dirty_modules:
            summary = self._module_cache.get(key)
            if summary:
                self._save_to_disk("module", key, summary)
        self._dirty_modules.clear()
        
        # Save dirty files
        for key in self._dirty_files:
            summary = self._file_cache.get(key)
            if summary:
                self._save_to_disk("file", key, summary)
        self._dirty_files.clear()
        
        # Save metadata
        self._save_metadata()
    
    def warm_cache(
        self,
        nodes: List[CodeNode],
        summarizer: Any,
        max_level: str = "module",
        show_progress: bool = True
    ):
        """
        Pre-compute summaries up to specified level.
        
        Args:
            nodes: All code nodes
            summarizer: HierarchicalSummarizer instance
            max_level: Maximum level to pre-compute (module, file)
            show_progress: Show progress
        """
        from knowledge.summarizer import Summary
        
        if show_progress:
            print(f"[Cache] Warming cache up to {max_level} level...")
        
        # Group nodes by file
        files: Dict[str, List[CodeNode]] = {}
        for node in nodes:
            if node.file_path not in files:
                files[node.file_path] = []
            files[node.file_path].append(node)
        
        # Pre-compute file summaries
        if max_level in ("file", "module", "project"):
            if show_progress:
                print(f"[Cache] Processing {len(files)} files...")
            
            for file_path, file_nodes in files.items():
                content = "".join(n.content for n in file_nodes)
                content_hash = self._compute_hash(content)
                
                self.get_or_create(
                    level="file",
                    key=file_path,
                    content_hash=content_hash,
                    generator=lambda fp=file_path, fn=file_nodes: self._create_file_summary(
                        summarizer, fp, fn
                    )
                )
        
        # Pre-compute module summaries
        if max_level in ("module", "project"):
            modules: Dict[str, List[str]] = {}
            for file_path in files.keys():
                module_name = self._get_module_for_file(file_path)
                if module_name not in modules:
                    modules[module_name] = []
                modules[module_name].append(file_path)
            
            if show_progress:
                print(f"[Cache] Processing {len(modules)} modules...")
            
            for module_name, module_files in modules.items():
                # Collect file summaries for this module
                file_summaries = []
                for fp in module_files:
                    cached = self.get("file", fp)
                    if cached:
                        file_summaries.append(cached)
                
                if file_summaries:
                    content_hash = self._compute_hash(
                        "".join(s.content for s in file_summaries)
                    )
                    
                    self.get_or_create(
                        level="module",
                        key=module_name,
                        content_hash=content_hash,
                        generator=lambda mn=module_name, fs=file_summaries: self._create_module_summary(
                            summarizer, mn, fs
                        )
                    )
        
        # Flush to disk
        self.flush()
        
        if show_progress:
            print(f"[Cache] Cache warmed: {len(self._module_cache)} modules, {len(self._file_cache)} files")
    
    def _create_file_summary(
        self, 
        summarizer: Any, 
        file_path: str, 
        nodes: List[CodeNode]
    ) -> CachedSummary:
        """Create file summary using summarizer."""
        summary = summarizer.summarize_file(file_path, nodes)
        return CachedSummary(
            id=f"file:{file_path}",
            level="file",
            name=Path(file_path).name,
            content=summary.content,
            children_ids=summary.children_ids,
            metadata=summary.metadata
        )
    
    def _create_module_summary(
        self,
        summarizer: Any,
        module_name: str,
        file_summaries: List[CachedSummary]
    ) -> CachedSummary:
        """Create module summary using summarizer."""
        # Convert CachedSummary to Summary for summarizer
        from knowledge.summarizer import Summary
        
        summaries = [
            Summary(
                id=s.id,
                level=s.level,
                name=s.name,
                content=s.content,
                children_ids=s.children_ids,
                metadata=s.metadata
            )
            for s in file_summaries
        ]
        
        summary = summarizer.summarize_module(module_name, summaries)
        return CachedSummary(
            id=f"module:{module_name}",
            level="module",
            name=module_name,
            content=summary.content,
            children_ids=summary.children_ids,
            metadata=summary.metadata
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "project_cached": self._project_cache is not None,
            "modules_in_memory": len(self._module_cache),
            "files_in_memory": len(self._file_cache),
            "functions_in_memory": len(self._function_cache),
            "dirty_modules": len(self._dirty_modules),
            "dirty_files": len(self._dirty_files),
            "cache_dir": str(self.cache_dir),
            "last_update": self._metadata.get("last_update", 0),
        }
    
    def clear(self):
        """Clear all caches (memory and disk)."""
        self._project_cache = None
        self._module_cache.clear()
        self._file_cache.clear()
        self._function_cache.clear()
        self._dirty_modules.clear()
        self._dirty_files.clear()
        
        # Clear disk cache
        import shutil
        for subdir in ["modules", "files", "functions"]:
            path = self.cache_dir / subdir
            if path.exists():
                shutil.rmtree(path)
        
        # Remove project summary
        project_path = self._get_cache_path("project")
        if project_path.exists():
            project_path.unlink()
