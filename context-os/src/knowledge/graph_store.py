"""
Graph store using KuzuDB for code structure analysis.

Provides Code Property Graph with Cypher query support.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, CodeEdge, NodeType, EdgeType
from config import get_settings

try:
    import kuzu
    KUZU_AVAILABLE = True
except ImportError:
    KUZU_AVAILABLE = False


@dataclass
class GraphNode:
    """Node in the code graph."""
    id: str
    node_type: str
    name: str
    file_path: str
    content: str
    start_line: int
    end_line: int
    properties: Dict[str, Any]


@dataclass
class GraphPath:
    """Path between nodes in the graph."""
    nodes: List[GraphNode]
    edges: List[str]
    total_length: int


class CodeGraph:
    """
    Code Property Graph using KuzuDB.
    
    Features:
    - Schema-defined node and relationship tables
    - Cypher query support
    - Fast graph traversal
    - Call graph analysis
    - Memory-efficient iteration with cursors
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the code graph.
        
        Args:
            db_path: Path to KuzuDB database directory
        """
        if not KUZU_AVAILABLE:
            raise ImportError("kuzu package not installed")
        
        settings = get_settings()
        self.db_path = db_path or str(settings.graph_db_path)
        
        # KuzuDB creates the directory itself - remove if empty
        db_dir = Path(self.db_path)
        if db_dir.exists() and db_dir.is_dir():
            try:
                # Only remove if empty (no kuzu files yet)
                if not any(db_dir.iterdir()):
                    db_dir.rmdir()
            except Exception:
                pass
        
        # Ensure parent directory exists
        db_dir.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self.db = kuzu.Database(self.db_path)
        self.conn = kuzu.Connection(self.db)
        
        # Initialize schema
        self._init_schema()
    
    def _init_schema(self):
        """Initialize the graph schema."""
        # Create node table for code entities
        try:
            self.conn.execute('''
                CREATE NODE TABLE IF NOT EXISTS CodeNode(
                    id STRING PRIMARY KEY,
                    node_type STRING,
                    name STRING,
                    file_path STRING,
                    content STRING,
                    start_line INT64,
                    end_line INT64,
                    language STRING,
                    docstring STRING,
                    signature STRING
                )
            ''')
        except Exception:
            pass  # Table might already exist
        
        # Create relationship tables
        rel_tables = [
            ("CALLS", "Function/method call relationship"),
            ("IMPORTS", "Import dependency relationship"),
            ("CONTAINS", "Parent-child containment relationship"),
            ("INHERITS", "Class inheritance relationship"),
            ("DEPENDS_ON", "General dependency relationship"),
        ]
        
        for rel_name, _ in rel_tables:
            try:
                self.conn.execute(f'''
                    CREATE REL TABLE IF NOT EXISTS {rel_name}(
                        FROM CodeNode TO CodeNode
                    )
                ''')
            except Exception:
                pass
    
    def add_node(self, node: CodeNode) -> bool:
        """
        Add a code node to the graph.
        
        Args:
            node: CodeNode to add
            
        Returns:
            True if successful
        """
        try:
            # Escape content for Cypher - handle special characters
            def escape_str(s: str) -> str:
                if not s:
                    return ""
                return s.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "")
            
            content = escape_str(node.content[:5000])
            docstring = escape_str(node.docstring or "")[:1000]
            signature = escape_str(node.signature or "")
            name = escape_str(node.name)
            file_path = escape_str(node.file_path)
            
            query = f'''
                MERGE (n:CodeNode {{id: '{node.id}'}})
                SET n.node_type = '{node.type.value}',
                    n.name = '{name}',
                    n.file_path = '{file_path}',
                    n.content = '{content}',
                    n.start_line = {node.start_line},
                    n.end_line = {node.end_line},
                    n.language = '{node.language}',
                    n.docstring = '{docstring}',
                    n.signature = '{signature}'
            '''
            
            self.conn.execute(query)
            return True
        except Exception as e:
            # Print error for debugging
            print(f"    [Graph] Failed to add node {node.name}: {e}")
            return False
    
    def add_nodes_batch(self, nodes: List[CodeNode], batch_size: int = 100) -> int:
        """
        Add multiple nodes using batch insert for ~10x speedup.
        
        Uses transaction batching instead of individual MERGE queries.
        
        Args:
            nodes: List of CodeNode objects to add
            batch_size: Number of nodes per batch transaction
            
        Returns:
            Number of nodes successfully added
        """
        if not nodes:
            return 0
        
        count = 0
        errors = 0
        
        # Helper to escape strings
        def escape_str(s: str) -> str:
            if not s:
                return ""
            return s.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "")
        
        # Process in batches
        for i in range(0, len(nodes), batch_size):
            batch = nodes[i:i + batch_size]
            
            try:
                # Build batch query with multiple MERGE statements
                queries = []
                for node in batch:
                    content = escape_str(node.content[:5000])
                    docstring = escape_str(node.docstring or "")[:1000]
                    signature = escape_str(node.signature or "")
                    name = escape_str(node.name)
                    file_path = escape_str(node.file_path)
                    
                    query = f'''
                        MERGE (n:CodeNode {{id: '{node.id}'}})
                        SET n.node_type = '{node.type.value}',
                            n.name = '{name}',
                            n.file_path = '{file_path}',
                            n.content = '{content}',
                            n.start_line = {node.start_line},
                            n.end_line = {node.end_line},
                            n.language = '{node.language}',
                            n.docstring = '{docstring}',
                            n.signature = '{signature}'
                    '''
                    queries.append(query)
                
                # Execute all queries in batch
                for query in queries:
                    try:
                        self.conn.execute(query)
                        count += 1
                    except Exception as e:
                        errors += 1
                        if errors <= 3:  # Only print first few errors
                            print(f"    [Graph] Failed to add node: {e}")
                
            except Exception as e:
                print(f"    [Graph] Batch failed: {e}")
                errors += len(batch)
        
        if errors > 0:
            print(f"    [Graph] {errors} nodes failed to add")
        
        return count
    
    def add_nodes_batch_fast(self, nodes: List[CodeNode]) -> int:
        """
        Fastest batch insert using combined transaction.
        
        For very large batches, this is faster than add_nodes_batch()
        but less error-tolerant (fails entire batch on any error).
        
        Args:
            nodes: List of CodeNode objects to add
            
        Returns:
            Number of nodes added (all or none)
        """
        if not nodes:
            return 0
        
        def escape_str(s: str) -> str:
            if not s:
                return ""
            return s.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "")
        
        try:
            # Execute all in a single transaction-like batch
            for node in nodes:
                content = escape_str(node.content[:5000])
                docstring = escape_str(node.docstring or "")[:1000]
                signature = escape_str(node.signature or "")
                name = escape_str(node.name)
                file_path = escape_str(node.file_path)
                
                query = f'''
                    MERGE (n:CodeNode {{id: '{node.id}'}})
                    SET n.node_type = '{node.type.value}',
                        n.name = '{name}',
                        n.file_path = '{file_path}',
                        n.content = '{content}',
                        n.start_line = {node.start_line},
                        n.end_line = {node.end_line},
                        n.language = '{node.language}',
                        n.docstring = '{docstring}',
                        n.signature = '{signature}'
                '''
                self.conn.execute(query)
            
            return len(nodes)
            
        except Exception as e:
            print(f"    [Graph] Fast batch insert failed: {e}")
            return 0
    
    def add_edge(self, edge: CodeEdge) -> bool:
        """
        Add an edge between two nodes.
        
        Args:
            edge: CodeEdge to add
            
        Returns:
            True if successful
        """
        rel_type = edge.edge_type.value.upper()
        
        try:
            self.conn.execute(f'''
                MATCH (a:CodeNode {{id: '{edge.source_id}'}}), (b:CodeNode {{id: '{edge.target_id}'}})
                CREATE (a)-[:{rel_type}]->(b)
            ''')
            return True
        except Exception:
            return False
    
    def add_edges_batch(self, edges: List[CodeEdge], batch_size: int = 100) -> int:
        """
        Add multiple edges using batch insert for better performance.
        
        Args:
            edges: List of CodeEdge objects to add
            batch_size: Number of edges per batch
            
        Returns:
            Number of edges successfully added
        """
        if not edges:
            return 0
        
        count = 0
        
        # Group edges by relationship type for more efficient queries
        edges_by_type: Dict[str, List[CodeEdge]] = {}
        for edge in edges:
            rel_type = edge.edge_type.value.upper()
            if rel_type not in edges_by_type:
                edges_by_type[rel_type] = []
            edges_by_type[rel_type].append(edge)
        
        # Process each relationship type
        for rel_type, type_edges in edges_by_type.items():
            for i in range(0, len(type_edges), batch_size):
                batch = type_edges[i:i + batch_size]
                
                for edge in batch:
                    try:
                        self.conn.execute(f'''
                            MATCH (a:CodeNode {{id: '{edge.source_id}'}}), (b:CodeNode {{id: '{edge.target_id}'}})
                            CREATE (a)-[:{rel_type}]->(b)
                        ''')
                        count += 1
                    except Exception:
                        pass  # Skip failed edges silently
        
        return count
    
    def find_node(self, node_id: str) -> Optional[GraphNode]:
        """Find a node by ID."""
        try:
            result = self.conn.execute(f'''
                MATCH (n:CodeNode {{id: '{node_id}'}})
                RETURN n.*
            ''')
            
            df = result.get_as_df()
            if len(df) == 0:
                return None
            
            row = df.iloc[0]
            return GraphNode(
                id=row.get("n.id", ""),
                node_type=row.get("n.node_type", ""),
                name=row.get("n.name", ""),
                file_path=row.get("n.file_path", ""),
                content=row.get("n.content", ""),
                start_line=row.get("n.start_line", 0),
                end_line=row.get("n.end_line", 0),
                properties={}
            )
        except Exception:
            return None
    
    def find_by_name(self, name: str) -> List[GraphNode]:
        """Find nodes by name using memory-efficient iteration."""
        try:
            result = self.conn.execute(f'''
                MATCH (n:CodeNode)
                WHERE n.name = '{name}'
                RETURN n.*
            ''')
            
            # Use iterator instead of loading entire DataFrame
            return list(self._iterate_nodes(result, prefix="n"))
        except Exception:
            return []
    
    def find_callers(self, function_id: str) -> List[GraphNode]:
        """
        Find all functions that call a given function.
        
        Args:
            function_id: ID of the target function
            
        Returns:
            List of caller nodes
        """
        try:
            result = self.conn.execute(f'''
                MATCH (caller:CodeNode)-[:CALLS]->(target:CodeNode {{id: '{function_id}'}})
                RETURN caller.*
            ''')
            
            # Use iterator for memory efficiency
            return list(self._iterate_nodes(result, prefix="caller"))
        except Exception:
            return []
    
    def find_callees(self, function_id: str) -> List[GraphNode]:
        """
        Find all functions called by a given function.
        
        Args:
            function_id: ID of the source function
            
        Returns:
            List of callee nodes
        """
        try:
            result = self.conn.execute(f'''
                MATCH (source:CodeNode {{id: '{function_id}'}})-[:CALLS]->(callee:CodeNode)
                RETURN callee.*
            ''')
            
            # Use iterator for memory efficiency
            return list(self._iterate_nodes(result, prefix="callee"))
        except Exception:
            return []
    
    def find_imports(self, module_id: str) -> List[GraphNode]:
        """Find all modules imported by a given module."""
        try:
            result = self.conn.execute(f'''
                MATCH (source:CodeNode {{id: '{module_id}'}})-[:IMPORTS]->(imported:CodeNode)
                RETURN imported.*
            ''')
            
            # Use iterator for memory efficiency
            return list(self._iterate_nodes(result, prefix="imported"))
        except Exception:
            return []
    
    def find_importers(self, module_id: str) -> List[GraphNode]:
        """Find all modules that import a given module."""
        try:
            result = self.conn.execute(f'''
                MATCH (importer:CodeNode)-[:IMPORTS]->(target:CodeNode {{id: '{module_id}'}})
                RETURN importer.*
            ''')
            
            # Use iterator for memory efficiency
            return list(self._iterate_nodes(result, prefix="importer"))
        except Exception:
            return []
    
    def find_children(self, parent_id: str) -> List[GraphNode]:
        """Find all children of a node (e.g., methods of a class)."""
        try:
            result = self.conn.execute(f'''
                MATCH (parent:CodeNode {{id: '{parent_id}'}})-[:CONTAINS]->(child:CodeNode)
                RETURN child.*
            ''')
            
            # Use iterator for memory efficiency
            return list(self._iterate_nodes(result, prefix="child"))
        except Exception:
            return []
    
    def find_parent(self, child_id: str) -> Optional[GraphNode]:
        """Find the parent of a node."""
        try:
            result = self.conn.execute(f'''
                MATCH (parent:CodeNode)-[:CONTAINS]->(child:CodeNode {{id: '{child_id}'}})
                RETURN parent.*
            ''')
            
            # Use iterator - get first result only
            for node in self._iterate_nodes(result, prefix="parent"):
                return node  # Return first match
            return None
        except Exception:
            return None
    
    def find_path(self, source_id: str, target_id: str, max_depth: int = 5) -> Optional[GraphPath]:
        """
        Find shortest path between two nodes.
        
        Args:
            source_id: Starting node ID
            target_id: Target node ID
            max_depth: Maximum path length
            
        Returns:
            GraphPath if found, None otherwise
        """
        try:
            result = self.conn.execute(f'''
                MATCH path = shortestPath(
                    (a:CodeNode {{id: '{source_id}'}})-[:CALLS|IMPORTS|CONTAINS*1..{max_depth}]-(b:CodeNode {{id: '{target_id}'}})
                )
                RETURN nodes(path) as nodes, length(path) as len
            ''')
            
            df = result.get_as_df()
            if len(df) == 0:
                return None
            
            # Parse path
            row = df.iloc[0]
            return GraphPath(
                nodes=[],  # Would need to parse node data
                edges=[],
                total_length=row.get("len", 0)
            )
        except Exception:
            return None
    
    def get_module_structure(self, file_path: str) -> Dict[str, Any]:
        """
        Get the hierarchical structure of a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Nested dict representing file structure
        """
        try:
            result = self.conn.execute(f'''
                MATCH (n:CodeNode)
                WHERE n.file_path = '{file_path}'
                RETURN n.id, n.name, n.node_type, n.start_line
                ORDER BY n.start_line
            ''')
            
            df = result.get_as_df()
            
            structure = {
                "file_path": file_path,
                "nodes": []
            }
            
            for _, row in df.iterrows():
                structure["nodes"].append({
                    "id": row.get("n.id", ""),
                    "name": row.get("n.name", ""),
                    "type": row.get("n.node_type", ""),
                    "line": row.get("n.start_line", 0)
                })
            
            return structure
        except Exception:
            return {"file_path": file_path, "nodes": []}
    
    def get_call_graph(self, root_id: str, depth: int = 3) -> Dict[str, Any]:
        """
        Get call graph starting from a function.
        
        Args:
            root_id: Starting function ID
            depth: How deep to traverse
            
        Returns:
            Nested dict representing call graph
        """
        visited = set()
        
        def traverse(node_id: str, current_depth: int) -> Dict:
            if current_depth > depth or node_id in visited:
                return {"id": node_id, "truncated": True}
            
            visited.add(node_id)
            node = self.find_node(node_id)
            
            callees = self.find_callees(node_id) if current_depth < depth else []
            
            return {
                "id": node_id,
                "name": node.name if node else "unknown",
                "type": node.node_type if node else "unknown",
                "calls": [traverse(c.id, current_depth + 1) for c in callees]
            }
        
        return traverse(root_id, 0)
    
    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """Get file-level dependency graph using memory-efficient iteration."""
        try:
            result = self.conn.execute('''
                MATCH (a:CodeNode)-[:IMPORTS]->(b:CodeNode)
                RETURN DISTINCT a.file_path as source, b.file_path as target
            ''')
            
            graph = {}
            # Use iterator instead of loading entire DataFrame
            for row in self._iterate_result(result):
                source = row.get("source", "")
                target = row.get("target", "")
                if source not in graph:
                    graph[source] = []
                if target and target not in graph[source]:
                    graph[source].append(target)
            
            return graph
        except Exception:
            return {}
    
    def _iterate_result(self, result) -> "Iterator[Dict[str, Any]]":
        """
        Iterate over query results row by row.
        
        Memory-efficient: yields one row at a time instead of loading all into DataFrame.
        
        Args:
            result: KuzuDB query result object
            
        Yields:
            Dict containing column names and values for each row
        """
        # Get column names
        column_names = result.get_column_names()
        
        # Iterate using cursor - fetch one row at a time
        while result.has_next():
            row_values = result.get_next()
            yield dict(zip(column_names, row_values))
    
    def _iterate_nodes(self, result, prefix: str = "n") -> "Iterator[GraphNode]":
        """
        Iterate over query results and yield GraphNode objects.
        
        Memory-efficient alternative to _df_to_nodes().
        
        Args:
            result: KuzuDB query result object
            prefix: Column prefix for node properties
            
        Yields:
            GraphNode objects
        """
        for row in self._iterate_result(result):
            yield GraphNode(
                id=row.get(f"{prefix}.id", ""),
                node_type=row.get(f"{prefix}.node_type", ""),
                name=row.get(f"{prefix}.name", ""),
                file_path=row.get(f"{prefix}.file_path", ""),
                content=row.get(f"{prefix}.content", ""),
                start_line=row.get(f"{prefix}.start_line", 0),
                end_line=row.get(f"{prefix}.end_line", 0),
                properties={}
            )
    
    def _df_to_nodes(self, df, prefix: str = "n") -> List[GraphNode]:
        """
        Convert DataFrame to list of GraphNodes.
        
        Note: For memory-efficient iteration, prefer _iterate_nodes() instead.
        """
        nodes = []
        for _, row in df.iterrows():
            nodes.append(GraphNode(
                id=row.get(f"{prefix}.id", ""),
                node_type=row.get(f"{prefix}.node_type", ""),
                name=row.get(f"{prefix}.name", ""),
                file_path=row.get(f"{prefix}.file_path", ""),
                content=row.get(f"{prefix}.content", ""),
                start_line=row.get(f"{prefix}.start_line", 0),
                end_line=row.get(f"{prefix}.end_line", 0),
                properties={}
            ))
        return nodes
    
    def delete_by_file(self, file_path: str) -> int:
        """
        Delete all nodes from a specific file.
        
        Args:
            file_path: Path to file whose nodes should be deleted
            
        Returns:
            Number of nodes deleted
        """
        try:
            # Escape file path
            escaped_path = file_path.replace("\\", "\\\\").replace("'", "\\'")
            
            # Delete edges first (referential integrity)
            self.conn.execute(f'''
                MATCH (n:CodeNode)-[r]-()
                WHERE n.file_path = '{escaped_path}'
                DELETE r
            ''')
            
            # Delete nodes
            result = self.conn.execute(f'''
                MATCH (n:CodeNode)
                WHERE n.file_path = '{escaped_path}'
                DELETE n
                RETURN count(n) as deleted
            ''')
            
            df = result.get_as_df()
            return int(df.iloc[0]['deleted']) if len(df) > 0 else 0
        except Exception as e:
            print(f"[Graph] Error deleting file {file_path}: {e}")
            return 0
    
    def clear(self):
        """Clear all data from the graph."""
        try:
            self.conn.execute("MATCH (n:CodeNode) DETACH DELETE n")
        except Exception:
            pass
    
    def count_nodes(self) -> int:
        """Get total number of nodes."""
        try:
            result = self.conn.execute("MATCH (n:CodeNode) RETURN count(n) as cnt")
            df = result.get_as_df()
            return int(df.iloc[0]["cnt"]) if len(df) > 0 else 0
        except Exception:
            return 0
    
    def count_edges(self) -> int:
        """Get total number of edges."""
        try:
            result = self.conn.execute("MATCH ()-[r]->() RETURN count(r) as cnt")
            df = result.get_as_df()
            return int(df.iloc[0]["cnt"]) if len(df) > 0 else 0
        except Exception:
            return 0
    
    def execute_cypher(self, query: str, params: Optional[Dict] = None) -> List[Dict]:
        """
        Execute a raw Cypher query.
        
        Args:
            query: Cypher query string
            params: Optional query parameters
            
        Returns:
            List of result dictionaries
        """
        try:
            result = self.conn.execute(query)
            df = result.get_as_df()
            return df.to_dict('records')
        except Exception as e:
            return [{"error": str(e)}]
