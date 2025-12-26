"""
Meta-RAG Package for Context OS.

Full Meta-RAG implementation with:
- Query Decomposition
- Self-Reflection Loop
- Iterative Retrieval
- Confidence-based Decision Making
"""

from .decomposer import QueryDecomposer
from .reflection import ReflectionAgent, ReflectionAction
from .retriever import MetaRAGRetriever, MetaRAGConfig, MetaRAGResult

__all__ = [
    "QueryDecomposer",
    "ReflectionAgent",
    "ReflectionAction",
    "MetaRAGRetriever",
    "MetaRAGConfig",
    "MetaRAGResult",
]


def create_meta_rag(
    db_path: str,
    config: "MetaRAGConfig" = None
) -> "MetaRAGRetriever":
    """
    Factory function to create a fully configured Meta-RAG retriever.
    
    Args:
        db_path: Path to .context-os directory
        config: Optional configuration
        
    Returns:
        Configured MetaRAGRetriever instance
        
    Example:
        retriever = create_meta_rag("e:/my-project/.context-os")
        result = retriever.retrieve("How does authentication work?")
        print(f"Confidence: {result.confidence.overall}")
    """
    from pathlib import Path
    import sys
    
    # Ensure imports work
    src_path = Path(__file__).parent.parent
    sys.path.insert(0, str(src_path))
    
    from knowledge import VectorStore, CodeGraph, HierarchicalIndex
    from retrieval import HybridRetriever, get_reranker, QueryExpander
    from enhanced import UncertaintyDetector
    from embeddings import create_embedder
    
    db_path = Path(db_path)
    
    # Initialize components
    embedder = create_embedder()
    
    # Vector store
    vector_store = None
    vector_path = db_path / "vectors"
    if vector_path.exists():
        vector_store = VectorStore(str(vector_path), embedder=embedder)
    
    # Graph store
    graph_store = None
    graph_path = db_path / "graph"
    if graph_path.exists():
        graph_store = CodeGraph(str(graph_path))
    
    # Create components
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        graph_store=graph_store
    )
    
    decomposer = QueryDecomposer()
    reflection = ReflectionAgent()
    uncertainty = UncertaintyDetector()
    reranker = get_reranker()
    expander = QueryExpander()
    
    return MetaRAGRetriever(
        hybrid_retriever=hybrid_retriever,
        decomposer=decomposer,
        reflection=reflection,
        uncertainty=uncertainty,
        reranker=reranker,
        expander=expander,
        config=config
    )
