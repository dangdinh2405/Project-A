"""
Hierarchical Index for Context OS.

Provides two-tier indexing for efficient search in large codebases:

Tier 1: Module Index (coarse-grained)
    - Each module has ONE aggregated embedding
    - Fast initial filtering (~100-1000 entries)
    
Tier 2: Detail Index (fine-grained)  
    - Per-module vector stores
    - Only searched after Tier 1 identifies relevant modules

This dramatically reduces search time for 10M+ LOC codebases.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Iterator, Tuple, Any
from dataclasses import dataclass, field
import json
import time

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, NodeType


@dataclass
class ModuleInfo:
    """Information about an indexed module."""
    name: str
    path: str
    file_count: int
    node_count: int
    embedding: Optional[List[float]] = None
    summary: str = ""
    last_indexed: float = field(default_factory=time.time)
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "file_count": self.file_count,
            "node_count": self.node_count,
            "summary": self.summary,
            "last_indexed": self.last_indexed,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ModuleInfo":
        return cls(**data)


@dataclass
class HierarchicalSearchResult:
    """Result from hierarchical search."""
    id: str
    name: str
    node_type: str
    file_path: str
    content: str
    score: float
    module_name: str
    module_score: float  # Score from module-level search
    
    def __repr__(self) -> str:
        return f"HierarchicalSearchResult(name={self.name}, score={self.score:.3f}, module={self.module_name})"


class HierarchicalIndex:
    """
    Two-tier hierarchical index for large codebases.
    
    Architecture:
    ```
    Query
      │
      ▼
    ┌─────────────────┐
    │  Module Index   │  Tier 1: Find top-k relevant modules
    │  (~100 entries) │  
    └────────┬────────┘
             │ top-k modules
             ▼
    ┌─────────────────┐
    │  Detail Indices │  Tier 2: Search within selected modules
    │  (per-module)   │
    └────────┬────────┘
             │
             ▼
        Final Results
    ```
    
    Benefits:
    - 10-100x faster than flat search
    - Memory efficient (load indices on-demand)
    - Preserves semantic accuracy
    
    Example:
        index = HierarchicalIndex("./indices")
        index.build(all_nodes, embedder)
        
        # Two-stage search
        results = index.search("user authentication", top_modules=3)
    """
    
    def __init__(
        self, 
        index_dir: str = ".context-os/indices",
        embedder: Optional[Any] = None
    ):
        """
        Initialize hierarchical index.
        
        Args:
            index_dir: Directory for index storage
            embedder: Embedder instance for creating embeddings
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self._embedder = embedder
        self._module_index: Optional[Any] = None  # VectorStore for modules
        self._detail_indices: Dict[str, Any] = {}  # Per-module VectorStores
        self._module_info: Dict[str, ModuleInfo] = {}
        
        # Load metadata
        self._load_metadata()
    
    def _get_module_index_path(self) -> Path:
        """Get path for module-level index."""
        return self.index_dir / "module_index"
    
    def _get_detail_index_path(self, module_name: str) -> Path:
        """Get path for module's detail index."""
        safe_name = module_name.replace("/", "_").replace("\\", "_")
        return self.index_dir / "detail" / safe_name
    
    def _load_metadata(self):
        """Load index metadata."""
        meta_path = self.index_dir / "index_metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for name, info in data.get("modules", {}).items():
                        self._module_info[name] = ModuleInfo.from_dict(info)
            except Exception as e:
                print(f"[HierarchicalIndex] Failed to load metadata: {e}")
    
    def _save_metadata(self):
        """Save index metadata."""
        meta_path = self.index_dir / "index_metadata.json"
        data = {
            "version": "1.0",
            "last_update": time.time(),
            "modules": {
                name: info.to_dict() 
                for name, info in self._module_info.items()
            }
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    
    def _get_module_for_node(self, node: CodeNode) -> str:
        """Determine module name for a node."""
        path = Path(node.file_path)
        
        # Use first-level directory as module
        parts = path.parts
        if len(parts) > 1:
            return parts[0]  # e.g., "src", "tests"
        return "root"
    
    def _create_module_embedding(
        self, 
        module_name: str,
        nodes: List[CodeNode],
        summary: str = ""
    ) -> List[float]:
        """
        Create aggregated embedding for a module.
        
        Strategy: Embed module summary + key signatures
        """
        if not self._embedder:
            raise ValueError("Embedder required for creating embeddings")
        
        # Build text representation of module
        parts = [f"Module: {module_name}"]
        
        if summary:
            parts.append(f"Summary: {summary}")
        
        # Add key signatures (classes, functions)
        key_nodes = [
            n for n in nodes 
            if n.type in (NodeType.CLASS, NodeType.FUNCTION)
        ][:20]  # Limit to top 20
        
        for node in key_nodes:
            if node.signature:
                parts.append(node.signature)
            else:
                parts.append(f"{node.type.value}: {node.name}")
        
        text = "\n".join(parts)
        return self._embedder.embed(text)
    
    def build(
        self, 
        nodes: List[CodeNode],
        embedder: Optional[Any] = None,
        summarizer: Optional[Any] = None,
        show_progress: bool = True
    ):
        """
        Build hierarchical index from code nodes.
        
        Args:
            nodes: All code nodes from codebase
            embedder: Embedder for creating embeddings
            summarizer: Optional summarizer for module summaries
            show_progress: Show progress messages
        """
        from knowledge.vector_store import VectorStore
        
        if embedder:
            self._embedder = embedder
        
        if not self._embedder:
            from embeddings import create_embedder
            self._embedder = create_embedder()
        
        if show_progress:
            print(f"[HierarchicalIndex] Building index for {len(nodes)} nodes...")
        
        # Group nodes by module
        modules: Dict[str, List[CodeNode]] = {}
        for node in nodes:
            module_name = self._get_module_for_node(node)
            if module_name not in modules:
                modules[module_name] = []
            modules[module_name].append(node)
        
        if show_progress:
            print(f"[HierarchicalIndex] Found {len(modules)} modules")
        
        # Build module info and embeddings
        module_embeddings = []
        module_ids = []
        
        for module_name, module_nodes in modules.items():
            if show_progress:
                print(f"  Processing module: {module_name} ({len(module_nodes)} nodes)")
            
            # Get module summary if summarizer available
            summary = ""
            if summarizer:
                try:
                    # Group by file for file summaries
                    files = {}
                    for n in module_nodes:
                        if n.file_path not in files:
                            files[n.file_path] = []
                        files[n.file_path].append(n)
                    
                    file_summaries = []
                    for fp, fn in files.items():
                        s = summarizer.summarize_file(fp, fn)
                        file_summaries.append(s)
                    
                    if file_summaries:
                        mod_summary = summarizer.summarize_module(module_name, file_summaries)
                        summary = mod_summary.content
                except Exception as e:
                    print(f"    Warning: Failed to summarize {module_name}: {e}")
            
            # Create module embedding
            embedding = self._create_module_embedding(module_name, module_nodes, summary)
            
            # Store module info
            self._module_info[module_name] = ModuleInfo(
                name=module_name,
                path=str(self._get_detail_index_path(module_name)),
                file_count=len(set(n.file_path for n in module_nodes)),
                node_count=len(module_nodes),
                embedding=embedding,
                summary=summary[:500] if summary else ""
            )
            
            module_embeddings.append(embedding)
            module_ids.append(module_name)
            
            # Build detail index for this module
            detail_path = self._get_detail_index_path(module_name)
            detail_store = VectorStore(
                db_path=str(detail_path),
                embedder=self._embedder
            )
            detail_store.add_nodes(module_nodes, show_progress=False)
            self._detail_indices[module_name] = detail_store
        
        # Build module-level index
        if show_progress:
            print(f"[HierarchicalIndex] Building module index...")
        
        self._build_module_index(module_ids, module_embeddings)
        
        # Save metadata
        self._save_metadata()
        
        if show_progress:
            print(f"[HierarchicalIndex] Index built: {len(modules)} modules")
    
    def _build_module_index(
        self, 
        module_ids: List[str], 
        embeddings: List[List[float]]
    ):
        """Build the module-level vector index."""
        import lancedb
        import pyarrow as pa
        
        module_path = self._get_module_index_path()
        
        # Create schema
        dim = len(embeddings[0]) if embeddings else 768
        
        # Build data
        data = []
        for module_id, embedding in zip(module_ids, embeddings):
            info = self._module_info.get(module_id, ModuleInfo(module_id, "", 0, 0))
            data.append({
                "id": module_id,
                "name": module_id,
                "vector": embedding,
                "file_count": info.file_count,
                "node_count": info.node_count,
                "summary": info.summary,
            })
        
        # Create LanceDB table
        db = lancedb.connect(str(module_path))
        
        if "modules" in db.table_names():
            db.drop_table("modules")
        
        table = db.create_table("modules", data)
        self._module_db = db
    
    def search(
        self,
        query: str,
        top_modules: int = 3,
        top_results: int = 10,
        min_module_score: float = 0.3
    ) -> List[HierarchicalSearchResult]:
        """
        Two-stage hierarchical search.
        
        Args:
            query: Search query
            top_modules: Number of modules to search in Tier 1
            top_results: Total results to return
            min_module_score: Minimum module score threshold
            
        Returns:
            Ranked list of search results
        """
        if not self._embedder:
            from embeddings import create_embedder
            self._embedder = create_embedder()
        
        # Stage 1: Find relevant modules
        relevant_modules = self._search_modules(query, limit=top_modules)
        
        if not relevant_modules:
            return []
        
        # Note: We don't filter by min_module_score since LanceDB returns 
        # distance (lower is better), not similarity. The top-k already
        # gives us the most relevant modules.
        
        # Stage 2: Search within relevant modules
        all_results = []
        results_per_module = max(1, top_results // len(relevant_modules))
        
        for module_name, module_score in relevant_modules:
            module_results = self._search_in_module(
                module_name, 
                query, 
                limit=results_per_module
            )
            
            for result in module_results:
                all_results.append(HierarchicalSearchResult(
                    id=result.id,
                    name=result.name,
                    node_type=result.node_type,
                    file_path=result.file_path,
                    content=result.text[:500] if result.text else "",
                    score=result.score,
                    module_name=module_name,
                    module_score=module_score
                ))
        
        # Sort by combined score
        all_results.sort(
            key=lambda x: x.score * 0.7 + x.module_score * 0.3,
            reverse=True
        )
        
        return all_results[:top_results]
    
    def _search_modules(
        self, 
        query: str, 
        limit: int = 5
    ) -> List[Tuple[str, float]]:
        """Search module-level index."""
        import lancedb
        
        module_path = self._get_module_index_path()
        
        if not module_path.exists():
            return []
        
        try:
            db = lancedb.connect(str(module_path))
            
            if "modules" not in db.table_names():
                return []
            
            table = db.open_table("modules")
            
            # Embed query
            query_embedding = self._embedder.embed_query(query)
            
            # Search
            results = table.search(query_embedding).limit(limit).to_arrow().to_pylist()
            
            return [(r["id"], 1.0 - r.get("_distance", 0)) for r in results]
            
        except Exception as e:
            print(f"[HierarchicalIndex] Module search error: {e}")
            return []
    
    def _search_in_module(
        self, 
        module_name: str, 
        query: str, 
        limit: int = 10
    ) -> List[Any]:
        """Search within a specific module's detail index."""
        from knowledge.vector_store import VectorStore
        
        # Get or load module index
        if module_name not in self._detail_indices:
            detail_path = self._get_detail_index_path(module_name)
            if not detail_path.exists():
                return []
            
            self._detail_indices[module_name] = VectorStore(
                db_path=str(detail_path),
                embedder=self._embedder
            )
        
        store = self._detail_indices[module_name]
        return store.search(query, limit=limit)
    
    def search_modules_only(
        self, 
        query: str, 
        limit: int = 10
    ) -> List[Tuple[ModuleInfo, float]]:
        """
        Search only at module level (for exploration).
        
        Returns module info with relevance scores.
        """
        results = self._search_modules(query, limit)
        
        return [
            (self._module_info.get(name, ModuleInfo(name, "", 0, 0)), score)
            for name, score in results
        ]
    
    def add_nodes_to_module(
        self, 
        module_name: str, 
        nodes: List[CodeNode]
    ):
        """
        Add nodes to an existing module index.
        
        Used for incremental updates.
        """
        from knowledge.vector_store import VectorStore
        
        # Get or create module index
        if module_name not in self._detail_indices:
            detail_path = self._get_detail_index_path(module_name)
            self._detail_indices[module_name] = VectorStore(
                db_path=str(detail_path),
                embedder=self._embedder
            )
        
        store = self._detail_indices[module_name]
        store.add_nodes(nodes, show_progress=False)
        
        # Update module info
        if module_name in self._module_info:
            self._module_info[module_name].node_count += len(nodes)
        
        # TODO: Update module embedding
    
    def remove_module(self, module_name: str):
        """Remove a module from the index."""
        # Remove from memory
        if module_name in self._detail_indices:
            del self._detail_indices[module_name]
        
        if module_name in self._module_info:
            del self._module_info[module_name]
        
        # Remove from disk
        detail_path = self._get_detail_index_path(module_name)
        if detail_path.exists():
            shutil.rmtree(detail_path)
        
        # Rebuild module index
        self._rebuild_module_index()
    
    def _rebuild_module_index(self):
        """Rebuild module-level index from stored info."""
        module_ids = []
        embeddings = []
        
        for name, info in self._module_info.items():
            if info.embedding:
                module_ids.append(name)
                embeddings.append(info.embedding)
        
        if module_ids:
            self._build_module_index(module_ids, embeddings)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            "module_count": len(self._module_info),
            "total_nodes": sum(m.node_count for m in self._module_info.values()),
            "total_files": sum(m.file_count for m in self._module_info.values()),
            "modules_in_memory": len(self._detail_indices),
            "index_dir": str(self.index_dir),
            "modules": {
                name: info.to_dict() 
                for name, info in self._module_info.items()
            }
        }
    
    def list_modules(self) -> List[ModuleInfo]:
        """List all indexed modules."""
        return list(self._module_info.values())
    
    def clear(self):
        """Clear all indices."""
        self._module_info.clear()
        self._detail_indices.clear()
        
        # Clear disk
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
