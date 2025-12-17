"""
Incremental Indexing Demo - Shows how to use incremental indexing.

Usage:
    # First run - full index
    python examples/incremental_demo.py --codebase <path>
    
    # Subsequent runs - only changed files
    python examples/incremental_demo.py --codebase <path>
    
    # Force full reindex
    python examples/incremental_demo.py --codebase <path> --full
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import get_settings
from ingestion import IncrementalIndexer
from knowledge import VectorStore, CodeGraph


def main():
    parser = argparse.ArgumentParser(description="Incremental Indexing Demo")
    parser.add_argument(
        "--codebase",
        type=str,
        required=True,
        help="Path to codebase to index"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Force full reindex"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show index status only"
    )
    args = parser.parse_args()
    
    codebase_path = Path(args.codebase).resolve()
    
    print("=" * 60)
    print("  Incremental Indexing Demo")
    print("=" * 60)
    print(f"\nCodebase: {codebase_path}")
    
    # Initialize stores
    settings = get_settings()
    settings.ensure_directories()
    
    print("\nInitializing stores...")
    vector_store = VectorStore()
    graph_store = CodeGraph()
    
    # Initialize incremental indexer
    indexer = IncrementalIndexer(
        codebase_path=str(codebase_path),
        vector_store=vector_store,
        graph_store=graph_store
    )
    
    # Show status
    status = indexer.get_status()
    print(f"\nCurrent Status:")
    print(f"  Is Git Repo: {status['is_git_repo']}")
    print(f"  Last Indexed: {status['last_indexed'] or 'Never'}")
    print(f"  Last Commit: {status['last_commit'][:8] if status['last_commit'] else 'N/A'}")
    print(f"  Indexed Files: {status['indexed_files']}")
    print(f"  Total Nodes: {status['total_nodes']}")
    print(f"  Total Edges: {status['total_edges']}")
    
    if args.status:
        return
    
    # Run indexing
    print("\n" + "-" * 40)
    
    if args.full:
        print("\nPerforming FULL REINDEX...")
        report = indexer.full_reindex()
    else:
        needs_update = indexer.check_needs_update()
        if needs_update:
            print("\nPerforming INCREMENTAL INDEX...")
        else:
            print("\nIndex is up to date!")
            return
        report = indexer.index_changes()
    
    # Show report
    print("\n" + "-" * 40)
    print("\nIndexing Complete!")
    print(f"  Files Added: {report.added}")
    print(f"  Files Modified: {report.modified}")  
    print(f"  Files Deleted: {report.deleted}")
    print(f"  Nodes Added: {report.nodes_added}")
    print(f"  Edges Added: {report.edges_added}")
    print(f"  Errors: {report.errors}")
    print(f"  Duration: {report.duration_seconds:.2f}s")
    
    # Final status
    final_status = indexer.get_status()
    print(f"\nNew Status:")
    print(f"  Total Nodes: {final_status['total_nodes']}")
    print(f"  Total Edges: {final_status['total_edges']}")
    print(f"  Indexed Files: {final_status['indexed_files']}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
