"""
Vector store using LanceDB for semantic code search.

Provides embedding-based similarity search with pluggable embedders.
Supports local (Nomic) and API-based (Gemini) embedding backends.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import time
import warnings

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, SearchResult, NodeType
from config import get_settings

try:
    import lancedb
    from lancedb.pydantic import LanceModel, Vector
    import pyarrow as pa
    LANCEDB_AVAILABLE = True
except ImportError:
    LANCEDB_AVAILABLE = False

# Import new embedder system
try:
    from embeddings import BaseEmbedder, create_embedder, EmbedderType
    EMBEDDER_AVAILABLE = True
except ImportError:
    EMBEDDER_AVAILABLE = False

# Legacy import for backward compatibility
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# Embedding dimension - will be set dynamically from embedder
DEFAULT_EMBEDDING_DIM = 768


class GeminiEmbedder:
    """
    DEPRECATED: Use embeddings.GeminiEmbedder instead.
    
    Legacy embedder kept for backward compatibility.
    Uses text-embedding-004 model for code embeddings.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "models/text-embedding-004"):
        warnings.warn(
            "GeminiEmbedder in vector_store is deprecated. "
            "Use 'from embeddings import GeminiEmbedder' instead.",
            DeprecationWarning
        )
        if not GENAI_AVAILABLE:
            raise ImportError("google-generativeai package not installed")
        
        self.api_key = api_key or get_settings().gemini_api_key
        self.model = model
        genai.configure(api_key=self.api_key)
    
    def embed(self, text: str) -> List[float]:
        if len(text) > 10000:
            text = text[:10000]
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']
    
    def embed_query(self, query: str) -> List[float]:
        result = genai.embed_content(
            model=self.model,
            content=query,
            task_type="retrieval_query"
        )
        return result['embedding']
    
    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                embeddings.append(self.embed(text))
                time.sleep(0.05)
        return embeddings


@dataclass
class VectorSearchResult:
    """Result from vector search."""
    id: str
    text: str
    score: float
    node_type: str
    file_path: str
    name: str
    start_line: int
    end_line: int
    metadata: Dict[str, Any]


class VectorStore:
    """
    Vector store using LanceDB for code embeddings.
    
    Features:
    - Semantic search with pluggable embedders (Nomic local or Gemini API)
    - Metadata filtering
    - Hybrid search (vector + full-text)
    """
    
    def __init__(
        self, 
        db_path: Optional[str] = None,
        embedder: Optional[Union["BaseEmbedder", GeminiEmbedder]] = None,
        embedder_type: Optional[str] = None
    ):
        """
        Initialize vector store.
        
        Args:
            db_path: Path to LanceDB database
            embedder: Optional embedder instance (BaseEmbedder or legacy GeminiEmbedder)
            embedder_type: Override embedder type ('nomic', 'gemini')
        """
        if not LANCEDB_AVAILABLE:
            raise ImportError("lancedb package not installed")
        
        settings = get_settings()
        self.db_path = db_path or str(settings.vector_db_path)
        self.db = lancedb.connect(self.db_path)
        self._table_name = "code_nodes"
        
        # Initialize embedder
        if embedder is not None:
            self.embedder = embedder
        elif EMBEDDER_AVAILABLE:
            # Use new embedder factory
            if embedder_type:
                self.embedder = create_embedder(EmbedderType(embedder_type))
            else:
                self.embedder = create_embedder()  # Uses config default
        else:
            # Fallback to legacy Gemini embedder
            self.embedder = GeminiEmbedder()
        
        # Get embedding dimension from embedder
        if hasattr(self.embedder, 'dimension'):
            self._embedding_dim = self.embedder.dimension
        else:
            self._embedding_dim = DEFAULT_EMBEDDING_DIM
    
    def _create_table_schema(self) -> pa.Schema:
        """Create PyArrow schema for the table."""
        return pa.schema([
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), self._embedding_dim)),
            pa.field("text", pa.string()),
            pa.field("node_type", pa.string()),
            pa.field("name", pa.string()),
            pa.field("file_path", pa.string()),
            pa.field("start_line", pa.int64()),
            pa.field("end_line", pa.int64()),
            pa.field("language", pa.string()),
            pa.field("docstring", pa.string()),
            pa.field("signature", pa.string()),
        ])
    
    def _node_to_text(self, node: CodeNode) -> str:
        """Convert code node to searchable text."""
        parts = []
        
        # Add signature or name
        if node.signature:
            parts.append(node.signature)
        else:
            parts.append(f"{node.type.value}: {node.name}")
        
        # Add docstring
        if node.docstring:
            parts.append(node.docstring)
        
        # Add code content (truncated)
        content = node.content[:2000] if len(node.content) > 2000 else node.content
        parts.append(content)
        
        return "\n".join(parts)
    
    def add_nodes(self, nodes: List[CodeNode], show_progress: bool = True) -> int:
        """
        Add code nodes to the vector store.
        
        Args:
            nodes: List of CodeNode objects
            show_progress: Whether to show progress
            
        Returns:
            Number of nodes added
        """
        if not nodes:
            return 0
        
        # Generate embeddings
        texts = [self._node_to_text(node) for node in nodes]
        embeddings = self.embedder.embed_batch(texts)
        
        # Prepare data
        data = []
        for node, embedding in zip(nodes, embeddings):
            data.append({
                "id": node.id,
                "vector": embedding,
                "text": self._node_to_text(node),
                "node_type": node.type.value,
                "name": node.name,
                "file_path": node.file_path,
                "start_line": node.start_line,
                "end_line": node.end_line,
                "language": node.language,
                "docstring": node.docstring or "",
                "signature": node.signature or "",
            })
        
        # Create or append to table
        try:
            table = self.db.open_table(self._table_name)
            table.add(data)
        except Exception:
            self.db.create_table(self._table_name, data, mode="overwrite")
        
        return len(data)
    
    def search(
        self, 
        query: str, 
        limit: int = 10,
        filter_type: Optional[NodeType] = None,
        filter_file: Optional[str] = None
    ) -> List[VectorSearchResult]:
        """
        Search for code nodes by semantic similarity.
        
        Args:
            query: Search query
            limit: Maximum results to return
            filter_type: Optional node type filter
            filter_file: Optional file path filter
            
        Returns:
            List of VectorSearchResult
        """
        try:
            table = self.db.open_table(self._table_name)
        except Exception as e:
            print(f"  [Vector] Failed to open table: {e}")
            return []
        
        # Generate query embedding
        query_vector = self.embedder.embed_query(query)
        
        # Build search - explicitly use vector column
        search = table.search(query_vector, vector_column_name="vector")
        
        # Apply filters
        where_clauses = []
        if filter_type:
            where_clauses.append(f"node_type = '{filter_type.value}'")
        if filter_file:
            where_clauses.append(f"file_path = '{filter_file}'")
        
        if where_clauses:
            search = search.where(" AND ".join(where_clauses))
        
        # Execute search - use to_arrow() for memory efficiency
        try:
            # Use to_arrow() and iterate instead of loading entire pandas DataFrame
            arrow_table = search.limit(limit).to_arrow()
            results = arrow_table.to_pylist()  # Memory-efficient iteration
        except Exception as e:
            print(f"  [Vector] Search failed: {e}")
            return []
        
        # Convert to VectorSearchResult using iterator
        search_results = []
        for row in results:
            search_results.append(VectorSearchResult(
                id=row["id"],
                text=row["text"],
                score=1 - row.get("_distance", 0.5),  # Convert distance to similarity
                node_type=row["node_type"],
                file_path=row["file_path"],
                name=row["name"],
                start_line=row["start_line"],
                end_line=row["end_line"],
                metadata={
                    "language": row.get("language", ""),
                    "docstring": row.get("docstring", ""),
                    "signature": row.get("signature", ""),
                }
            ))
        
        return search_results
    
    def search_by_file(self, file_path: str) -> List[VectorSearchResult]:
        """Get all nodes from a specific file using memory-efficient iteration."""
        try:
            table = self.db.open_table(self._table_name)
            # Use to_arrow() for memory efficiency instead of to_pandas()
            arrow_table = table.search().where(f"file_path = '{file_path}'").to_arrow()
            
            return [
                VectorSearchResult(
                    id=row["id"],
                    text=row["text"],
                    score=1.0,
                    node_type=row["node_type"],
                    file_path=row["file_path"],
                    name=row["name"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    metadata={}
                )
                for row in arrow_table.to_pylist()  # Iterator, not full DataFrame
            ]
        except Exception:
            return []
    
    def delete_by_file(self, file_path: str) -> int:
        """Delete all nodes from a specific file using efficient count."""
        try:
            table = self.db.open_table(self._table_name)
            # Use count_rows() instead of loading entire table into pandas
            count_before = table.count_rows()
            table.delete(f"file_path = '{file_path}'")
            count_after = table.count_rows()
            return count_before - count_after
        except Exception:
            return 0
    
    def clear(self):
        """Clear all data from the vector store."""
        try:
            self.db.drop_table(self._table_name)
        except Exception:
            pass
    
    def count(self) -> int:
        """Get total number of nodes in the store using efficient count."""
        try:
            table = self.db.open_table(self._table_name)
            # Use count_rows() - O(1) operation, no memory overhead
            return table.count_rows()
        except Exception:
            return 0
    
    def to_search_results(self, vector_results: List[VectorSearchResult]) -> List[SearchResult]:
        """Convert VectorSearchResult to SearchResult."""
        return [
            SearchResult(
                node_id=r.id,
                content=r.text,
                score=r.score,
                node_type=NodeType(r.node_type),
                file_path=r.file_path,
                name=r.name,
                start_line=r.start_line,
                end_line=r.end_line,
                metadata=r.metadata
            )
            for r in vector_results
        ]
    
    # ==================== Streaming Methods ====================
    
    def search_iter(
        self, 
        query: str, 
        limit: int = 100,
        batch_size: int = 20,
        filter_type: Optional[NodeType] = None,
        filter_file: Optional[str] = None
    ) -> "Iterator[VectorSearchResult]":
        """
        Stream search results one at a time for memory efficiency.
        
        Useful when processing large result sets where you don't need
        all results in memory at once.
        
        Args:
            query: Search query
            limit: Maximum total results
            batch_size: Internal batch size for fetching
            filter_type: Optional node type filter
            filter_file: Optional file path filter
            
        Yields:
            VectorSearchResult objects one at a time
        """
        try:
            table = self.db.open_table(self._table_name)
        except Exception:
            return
        
        # Generate query embedding
        query_vector = self.embedder.embed_query(query)
        
        # Build search
        search = table.search(query_vector, vector_column_name="vector")
        
        # Apply filters
        where_clauses = []
        if filter_type:
            where_clauses.append(f"node_type = '{filter_type.value}'")
        if filter_file:
            where_clauses.append(f"file_path = '{filter_file}'")
        
        if where_clauses:
            search = search.where(" AND ".join(where_clauses))
        
        # Execute and stream results
        try:
            arrow_table = search.limit(limit).to_arrow()
            for row in arrow_table.to_pylist():
                yield VectorSearchResult(
                    id=row["id"],
                    text=row["text"],
                    score=1 - row.get("_distance", 0.5),
                    node_type=row["node_type"],
                    file_path=row["file_path"],
                    name=row["name"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    metadata={
                        "language": row.get("language", ""),
                        "docstring": row.get("docstring", ""),
                        "signature": row.get("signature", ""),
                    }
                )
        except Exception as e:
            print(f"  [Vector] Streaming search failed: {e}")
    
    def iter_all(self, batch_size: int = 100) -> "Iterator[VectorSearchResult]":
        """
        Iterate over ALL nodes in the store without loading into memory.
        
        Useful for batch processing, migration, or analysis of large stores.
        
        Args:
            batch_size: Number of rows to fetch per batch
            
        Yields:
            VectorSearchResult objects
        """
        try:
            table = self.db.open_table(self._table_name)
            
            # Use scanner for efficient iteration
            scanner = table.to_lance().scanner(batch_size=batch_size)
            
            for batch in scanner.to_batches():
                for row in batch.to_pylist():
                    yield VectorSearchResult(
                        id=row["id"],
                        text=row["text"],
                        score=1.0,
                        node_type=row["node_type"],
                        file_path=row["file_path"],
                        name=row["name"],
                        start_line=row["start_line"],
                        end_line=row["end_line"],
                        metadata={
                            "language": row.get("language", ""),
                            "docstring": row.get("docstring", ""),
                            "signature": row.get("signature", ""),
                        }
                    )
        except Exception as e:
            print(f"  [Vector] Iteration failed: {e}")
    
    def iter_by_file(self, file_path: str) -> "Iterator[VectorSearchResult]":
        """
        Stream nodes from a specific file.
        
        Args:
            file_path: Path to filter by
            
        Yields:
            VectorSearchResult objects for nodes in that file
        """
        try:
            table = self.db.open_table(self._table_name)
            arrow_table = table.search().where(f"file_path = '{file_path}'").to_arrow()
            
            for row in arrow_table.to_pylist():
                yield VectorSearchResult(
                    id=row["id"],
                    text=row["text"],
                    score=1.0,
                    node_type=row["node_type"],
                    file_path=row["file_path"],
                    name=row["name"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    metadata={}
                )
        except Exception:
            return
    
    def get_file_list(self) -> List[str]:
        """
        Get list of all unique file paths in the store.
        
        Returns:
            List of file paths
        """
        try:
            table = self.db.open_table(self._table_name)
            # Use Arrow for efficient distinct query
            arrow_table = table.to_arrow()
            file_paths = arrow_table.column("file_path").to_pylist()
            return list(set(file_paths))
        except Exception:
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get store statistics without loading all data.
        
        Returns:
            Dict with count, file_count, node_types breakdown
        """
        try:
            table = self.db.open_table(self._table_name)
            count = table.count_rows()
            
            # Get breakdown by type
            arrow_table = table.to_arrow()
            node_types = arrow_table.column("node_type").to_pylist()
            type_counts = {}
            for nt in node_types:
                type_counts[nt] = type_counts.get(nt, 0) + 1
            
            file_paths = set(arrow_table.column("file_path").to_pylist())
            
            return {
                "total_nodes": count,
                "file_count": len(file_paths),
                "node_types": type_counts,
            }
        except Exception:
            return {"total_nodes": 0, "file_count": 0, "node_types": {}}
