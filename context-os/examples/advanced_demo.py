"""
Advanced Retrieval Demo - Shows query expansion, reranking, and context enrichment.

Usage:
    python examples/advanced_demo.py --codebase <path> --query "lỗi 500 ở payment"
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import get_settings
from ingestion import ASTParser
from knowledge import VectorStore, CodeGraph
from enhanced import CodebaseDNAExtractor
from retrieval import (
    HybridRetriever, 
    QueryExpander, 
    get_reranker,
    ContextEnricher
)


def print_header(text: str):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str):
    print(f"\n[Step {step}] {text}")
    print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="Advanced Retrieval Demo")
    parser.add_argument(
        "--codebase",
        type=str,
        required=True,
        help="Path to codebase"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Lỗi 500 ở payment",
        help="Search query"
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable cross-encoder reranking"
    )
    args = parser.parse_args()
    
    codebase_path = Path(args.codebase).resolve()
    
    print_header("Advanced Retrieval Demo")
    print(f"Codebase: {codebase_path}")
    print(f"Query: {args.query}")
    
    settings = get_settings()
    settings.ensure_directories()
    
    # =========================================================================
    # Step 1: Parse codebase
    # =========================================================================
    print_step(1, "Parsing codebase...")
    
    parser = ASTParser()
    parse_results = parser.parse_directory(str(codebase_path))
    
    all_nodes = []
    for result in parse_results:
        all_nodes.extend(result.nodes)
    
    print(f"✓ Parsed {len(parse_results)} files, {len(all_nodes)} nodes")
    
    # =========================================================================
    # Step 2: Initialize stores
    # =========================================================================
    print_step(2, "Initializing knowledge stores...")
    
    vector_store = VectorStore()
    graph_store = CodeGraph()
    
    # Clear and add nodes (in real usage, use IncrementalIndexer)
    vector_store.clear()
    graph_store.clear()
    
    added = vector_store.add_nodes(all_nodes)
    graph_store.add_nodes_batch(all_nodes)
    
    for result in parse_results:
        graph_store.add_edges_batch(result.edges)
    
    print(f"✓ Vector store: {added} nodes")
    print(f"✓ Graph store: {graph_store.count_nodes()} nodes, {graph_store.count_edges()} edges")
    
    # =========================================================================
    # Step 3: Extract Codebase DNA
    # =========================================================================
    print_step(3, "Extracting Codebase DNA...")
    
    dna_extractor = CodebaseDNAExtractor()
    dna = dna_extractor.extract(all_nodes)
    
    print(f"✓ Architecture: {dna.architecture_type}")
    print(f"✓ Frameworks: {', '.join(dna.frameworks[:3])}")
    print(f"✓ Key Entities: {', '.join([e.name for e in dna.core_entities[:5]])}")
    
    # =========================================================================
    # Step 4: Initialize Advanced Components
    # =========================================================================
    print_step(4, "Initializing advanced components...")
    
    # Query Expander
    expander = QueryExpander()
    print("✓ QueryExpander initialized")
    
    # Reranker (optional)
    reranker = None
    if not args.no_rerank:
        try:
            # Check GPU availability
            import torch
            if torch.cuda.is_available():
                device = "cuda"
                print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            else:
                device = "cpu"
                print("⚠ CUDA not available, using CPU")
            
            reranker = get_reranker(
                model_name=settings.reranker_model,
                device=device
            )
            print(f"✓ Reranker initialized on {device}")
        except Exception as e:
            print(f"⚠ Reranker not available: {e}")
    
    # Context Enricher
    enricher = ContextEnricher(graph_store, vector_store)
    print("✓ ContextEnricher initialized")
    
    # Hybrid Retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store
    )
    print("✓ HybridRetriever initialized")
    
    # =========================================================================
    # Step 5: Run Advanced Search
    # =========================================================================
    print_step(5, f"Searching: '{args.query}'")
    
    result = retriever.advanced_search(
        query=args.query,
        codebase_dna=dna,
        expander=expander,
        reranker=reranker,
        enricher=enricher
    )
    
    print(f"\n✓ Found {result.total_found} results in {result.retrieval_time_ms:.2f}ms")
    
    # Show expanded queries
    if result.metadata.get("expanded_queries"):
        print(f"\n  Expanded queries:")
        for i, q in enumerate(result.metadata["expanded_queries"], 1):
            print(f"    {i}. {q}")
    
    # =========================================================================
    # Step 6: Show Results
    # =========================================================================
    print_step(6, "Top Results")
    
    for i, r in enumerate(result.results[:5], 1):
        print(f"\n  {i}. {r.name}")
        print(f"     File: {Path(r.file_path).name}:{r.start_line}")
        print(f"     Score: {r.score:.4f}")
        
        # Show enriched context
        if r.metadata.get("parent_name"):
            print(f"     Parent: {r.metadata['parent_name']}")
        if r.metadata.get("siblings"):
            print(f"     Siblings: {', '.join(r.metadata['siblings'][:3])}")
        if r.metadata.get("callers"):
            print(f"     Called by: {', '.join(r.metadata['callers'][:3])}")
        
        # Show code preview
        preview = r.content[:150].replace('\n', ' ')
        print(f"     Preview: {preview}...")
    
    # =========================================================================
    # Step 7: Build Context for LLM
    # =========================================================================
    print_step(7, "Building LLM Context")
    
    context = enricher.build_multi_context(result.results[:5], max_total_length=5000)
    print(f"✓ Context size: {len(context)} characters")
    print(f"\n--- Context Preview (first 500 chars) ---")
    print(context[:500])
    print("...")
    
    print_header("Demo Complete")


if __name__ == "__main__":
    main()
