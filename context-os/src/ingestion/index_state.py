"""
Index State - Persistent state management for incremental indexing.

Tracks what has been indexed and when.
"""

import json
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class IndexState:
    """
    Persistent state for incremental indexing.
    
    Tracks:
    - Last indexed commit
    - File content hashes
    - Index statistics
    """
    last_commit: Optional[str] = None
    last_indexed_at: Optional[str] = None
    indexed_files: Dict[str, str] = field(default_factory=dict)  # file_path -> content_hash
    total_nodes: int = 0
    total_edges: int = 0
    version: str = "1.0"
    
    def update_timestamp(self) -> None:
        """Update the last indexed timestamp."""
        self.last_indexed_at = datetime.now().isoformat()
    
    def add_file(self, file_path: str, content_hash: str) -> None:
        """Register a file as indexed."""
        self.indexed_files[file_path] = content_hash
    
    def remove_file(self, file_path: str) -> None:
        """Remove a file from the index."""
        if file_path in self.indexed_files:
            del self.indexed_files[file_path]
    
    def save(self, path: Path) -> None:
        """
        Save state to disk.
        
        Args:
            path: Path to save state file
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = asdict(self)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> "IndexState":
        """
        Load state from disk.
        
        Args:
            path: Path to state file
            
        Returns:
            IndexState instance (empty if file doesn't exist)
        """
        if not path.exists():
            return cls()
        
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            return cls(
                last_commit=data.get('last_commit'),
                last_indexed_at=data.get('last_indexed_at'),
                indexed_files=data.get('indexed_files', {}),
                total_nodes=data.get('total_nodes', 0),
                total_edges=data.get('total_edges', 0),
                version=data.get('version', '1.0')
            )
        except Exception:
            return cls()
    
    def clear(self) -> None:
        """Clear all state."""
        self.last_commit = None
        self.last_indexed_at = None
        self.indexed_files = {}
        self.total_nodes = 0
        self.total_edges = 0


@dataclass
class IndexReport:
    """Report from an indexing operation."""
    added: int = 0
    modified: int = 0
    deleted: int = 0
    errors: int = 0
    nodes_added: int = 0
    edges_added: int = 0
    duration_seconds: float = 0.0
    
    @property
    def total_files(self) -> int:
        return self.added + self.modified + self.deleted
    
    @property
    def success(self) -> bool:
        return self.errors == 0
    
    def __str__(self) -> str:
        return (
            f"IndexReport: {self.added} added, {self.modified} modified, "
            f"{self.deleted} deleted ({self.nodes_added} nodes, {self.errors} errors) "
            f"in {self.duration_seconds:.2f}s"
        )
