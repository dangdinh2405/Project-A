"""
Inspect Context OS Data.

View data inside vectors/, indices/, graph/ stores.

Usage:
    python inspect_data.py <context_path>
    python inspect_data.py <context_path> --query "authentication"
"""

import sys
import argparse
from pathlib import Path

# Add context-os to path
CONTEXT_OS_PATH = Path(__file__).parent.parent.parent / "context-os" / "src"
sys.path.insert(0, str(CONTEXT_OS_PATH))


def inspect_vectors(context_path: str, query: str = None, limit: int = 10):
    """Inspect Vector Store data."""
    print("\n" + "="*60)
    print("🔍 VECTOR STORE")
    print("="*60)
    
    vector_path = Path(context_path) / "vectors"
    if not vector_path.exists():
        print("❌ vectors/ not found")
        return
    
    try:
        from knowledge import VectorStore
        from embeddings import create_embedder
        
        embedder = create_embedder()
        store = VectorStore(str(vector_path), embedder=embedder)
        
        count = store.count() if hasattr(store, 'count') else "N/A"
        print(f"\n📊 Total nodes: {count}")
        
        if query:
            print(f"\n🔎 Search: '{query}'")
            # VectorStore.search returns List[VectorSearchResult]
            results = store.search(query, limit=limit)
            for i, result in enumerate(results[:limit], 1):
                print(f"\n   {i}. [{result.score:.3f}] {result.name}")
                print(f"      Type: {result.node_type}")
                print(f"      File: {Path(result.file_path).name}")
        else:
            print(f"\n💡 Tip: Use --query to search")
            print(f"   Example: --query 'authentication'")
                
    except Exception as e:
        print(f"❌ Error: {e}")


def inspect_graph(context_path: str, query: str = None, limit: int = 10):
    """Inspect Graph Store data."""
    print("\n" + "="*60)
    print("🔗 GRAPH STORE")
    print("="*60)
    
    graph_path = Path(context_path) / "graph"
    if not graph_path.exists():
        print("❌ graph/ not found")
        return
    
    try:
        from knowledge import CodeGraph
        
        graph = CodeGraph(str(graph_path))
        print(f"\n📊 Graph loaded from: {graph_path}")
        
        if query:
            print(f"\n🔎 Find: '{query}'")
            nodes = graph.find_by_name(query)
            nodes = nodes[:limit] if nodes else []
            
            if not nodes:
                print(f"   No nodes found matching '{query}'")
            
            for node in nodes:
                node_type = node.node_type if hasattr(node, 'node_type') else 'unknown'
                print(f"\n   📦 {node.name} ({node_type})")
                print(f"      File: {Path(node.file_path).name}")
        else:
            # Query raw to get all nodes
            print(f"\n� Sample nodes (first {limit}):")
            try:
                result = graph.conn.execute(f"MATCH (n:CodeNode) RETURN n.* LIMIT {limit}")
                rows = result.get_as_df() if hasattr(result, 'get_as_df') else None
                
                if rows is not None and len(rows) > 0:
                    for i, row in rows.iterrows():
                        name = row.get('n.name', 'unknown')
                        node_type = row.get('n.node_type', 'unknown')
                        file_path = row.get('n.file_path', '')
                        print(f"   {i+1}. {name} ({node_type})")
                        print(f"      File: {Path(file_path).name if file_path else 'N/A'}")
                else:
                    print(f"   No nodes in graph")
            except Exception as e:
                print(f"   Could not list nodes: {e}")
                
    except Exception as e:
        print(f"❌ Error: {e}")


def inspect_indices(context_path: str, query: str = None, limit: int = 10):
    """Inspect Hierarchical Index data."""
    print("\n" + "="*60)
    print("📊 HIERARCHICAL INDEX")
    print("="*60)
    
    index_path = Path(context_path) / "indices"
    if not index_path.exists():
        print("❌ indices/ not found")
        return
    
    try:
        from knowledge import HierarchicalIndex
        from embeddings import create_embedder
        
        embedder = create_embedder()
        index = HierarchicalIndex(str(index_path), embedder=embedder)
        
        stats = index.get_stats()
        print(f"\n📊 Stats:")
        print(f"   Modules: {stats.get('module_count', 'N/A')}")
        print(f"   Total nodes: {stats.get('total_nodes', 'N/A')}")
        
        # List modules from metadata
        meta_file = index_path / "metadata.json"
        if meta_file.exists():
            import json
            meta = json.loads(meta_file.read_text())
            modules = meta.get("modules", {})
            print(f"\n📦 Modules ({len(modules)}):")
            for name, info in list(modules.items())[:10]:
                if isinstance(info, dict):
                    node_count = info.get("node_count", 0)
                    print(f"   - {name}: {node_count} nodes")
                else:
                    print(f"   - {name}")
        
        if query:
            print(f"\n🔎 Search: '{query}'")
            # search returns List[SearchResult] without limit param
            results = index.search(query)
            for i, result in enumerate(results[:limit], 1):
                node = result.node if hasattr(result, 'node') else result
                score = result.score if hasattr(result, 'score') else 0
                node_type = node.node_type if hasattr(node, 'node_type') else 'unknown'
                print(f"\n   {i}. [{score:.3f}] {node.name}")
                print(f"      Type: {node_type}")
                print(f"      File: {Path(node.file_path).name}")
                
    except Exception as e:
        print(f"❌ Error: {e}")


def inspect_all(context_path: str, query: str = None, limit: int = 5):
    """Inspect all stores."""
    print("="*60)
    print(f"📂 Context: {context_path}")
    print("="*60)
    
    inspect_vectors(context_path, query, limit)
    inspect_graph(context_path, query, limit)
    inspect_indices(context_path, query, limit)
    
    print("\n" + "="*60)
    print("✅ Inspection complete")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Inspect Context OS data")
    parser.add_argument("path", help="Path to .context-os directory")
    parser.add_argument("--query", "-q", default=None, help="Search query")
    parser.add_argument("--limit", "-n", type=int, default=10, help="Max results")
    
    args = parser.parse_args()
    inspect_all(args.path, args.query, args.limit)


if __name__ == "__main__":
    main()
