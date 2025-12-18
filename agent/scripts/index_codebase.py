"""
Index Codebase Script.

Indexes a codebase for use with the Multi-Agent System.
Creates Vector Store, Graph Store, and Hierarchical Index.
"""

import sys
from pathlib import Path
import time

# Add context-os to path
CONTEXT_OS_PATH = Path(__file__).parent.parent.parent / "context-os" / "src"
sys.path.insert(0, str(CONTEXT_OS_PATH))


def index_codebase(
    codebase_path: str,
    output_path: str = None,
    extensions: list = None
):
    """
    Index a codebase for agent use.
    
    Args:
        codebase_path: Path to codebase to index
        output_path: Where to store indexes (default: codebase/.context-os)
        extensions: File extensions to index (default: ['.py'])
    """
    codebase = Path(codebase_path)
    output = Path(output_path) if output_path else codebase / ".context-os"
    extensions = extensions or ['.py']
    
    print(f"="*60)
    print(f"Indexing Codebase: {codebase}")
    print(f"Output: {output}")
    print(f"Extensions: {extensions}")
    print(f"="*60)
    
    # Create output directory
    output.mkdir(parents=True, exist_ok=True)
    
    # Import Context OS components
    try:
        from ingestion import ASTParser
        from knowledge import VectorStore, CodeGraph, HierarchicalIndex
        from embeddings import create_embedder
        print("✅ Context OS components loaded")
    except ImportError as e:
        print(f"❌ Failed to import Context OS: {e}")
        return False
    
    # Initialize embedder
    print("\n[1/5] Initializing embedder...")
    start = time.time()
    embedder = create_embedder()
    print(f"✅ Embedder ready ({time.time()-start:.1f}s)")
    
    # Parse codebase
    print("\n[2/5] Parsing codebase...")
    start = time.time()
    parser = ASTParser()
    
    all_nodes = []
    file_count = 0
    
    for ext in extensions:
        for file_path in codebase.glob(f"**/*{ext}"):
            # Skip hidden folders and common excludes
            if any(part.startswith('.') for part in file_path.parts):
                continue
            if '__pycache__' in str(file_path) or 'node_modules' in str(file_path):
                continue
            
            try:
                result = parser.parse_file(str(file_path))
                if result.success and result.nodes:
                    all_nodes.extend(result.nodes)
                file_count += 1
                
                if file_count % 10 == 0:
                    print(f"   Parsed {file_count} files, {len(all_nodes)} nodes...")
                    
            except Exception as e:
                print(f"   ⚠️ Failed to parse {file_path}: {e}")
    
    print(f"✅ Parsed {file_count} files, {len(all_nodes)} nodes ({time.time()-start:.1f}s)")
    
    if not all_nodes:
        print("❌ No code nodes found!")
        return False
    
    # Create Vector Store
    print("\n[3/5] Creating Vector Store...")
    start = time.time()
    vector_path = output / "vectors"
    vector_path.mkdir(exist_ok=True)
    
    vector_store = VectorStore(
        db_path=str(vector_path),
        embedder=embedder
    )
    
    # Insert in batches
    batch_size = 50
    for i in range(0, len(all_nodes), batch_size):
        batch = all_nodes[i:i+batch_size]
        vector_store.add_nodes(batch)
        print(f"   Indexed {min(i+batch_size, len(all_nodes))}/{len(all_nodes)} nodes...")
    
    print(f"✅ Vector Store ready ({time.time()-start:.1f}s)")
    
    # Create Graph Store
    print("\n[4/5] Creating Graph Store...")
    start = time.time()
    graph_path = output / "graph"
    graph_path.mkdir(exist_ok=True)
    
    try:
        graph_store = CodeGraph(str(graph_path))
        added = graph_store.add_nodes_batch(all_nodes)
        print(f"✅ Graph Store ready: {added} nodes ({time.time()-start:.1f}s)")
    except Exception as e:
        print(f"⚠️ Graph Store skipped: {e}")
    
    # Create Hierarchical Index
    print("\n[5/5] Creating Hierarchical Index...")
    start = time.time()
    index_path = output / "indices"
    index_path.mkdir(exist_ok=True)
    
    try:
        hier_index = HierarchicalIndex(
            str(index_path),
            embedder=embedder
        )
        
        # Build index from all nodes
        hier_index.build(all_nodes, embedder=embedder, show_progress=True)
        
        print(f"✅ Hierarchical Index ready ({time.time()-start:.1f}s)")
    except Exception as e:
        print(f"⚠️ Hierarchical Index skipped: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("INDEXING COMPLETE")
    print("="*60)
    print(f"Files indexed: {file_count}")
    print(f"Nodes indexed: {len(all_nodes)}")
    print(f"Output path: {output}")
    print("\nYou can now use ContextOSFacade with:")
    print(f'  facade = ContextOSFacade("{codebase}", db_path="{output}")')
    
    return True


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Index codebase for MAS")
    parser.add_argument(
        "codebase",
        nargs="?",
        default=str(Path(__file__).parent.parent.parent / "context-os"),
        help="Path to codebase to index"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output path for indexes"
    )
    parser.add_argument(
        "--extensions", "-e",
        nargs="+",
        default=[".py"],
        help="File extensions to index"
    )
    
    args = parser.parse_args()
    
    success = index_codebase(
        args.codebase,
        args.output,
        args.extensions
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
