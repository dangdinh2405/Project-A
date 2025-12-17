"""
Context OS Demo - End-to-end demonstration of the system.

Usage:
    python examples/demo.py --codebase <path_to_codebase>
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import get_settings, configure
from models import QueryIntent


def print_header(text: str):
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str):
    """Print a step."""
    print(f"\n[Step {step}] {text}")
    print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="Context OS Demo")
    parser.add_argument(
        "--codebase", 
        type=str, 
        default=".",
        help="Path to codebase to analyze"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What are the main components of this codebase?",
        help="Query to answer"
    )
    args = parser.parse_args()
    
    codebase_path = Path(args.codebase).resolve()
    
    print_header("Context OS Demo")
    print(f"Codebase: {codebase_path}")
    print(f"Query: {args.query}")
    
    # =========================================================================
    # Step 1: Parse codebase
    # =========================================================================
    print_step(1, "Parsing codebase with Tree-sitter...")
    
    try:
        from ingestion.ast_parser import ASTParser
        
        parser = ASTParser()
        parse_results = parser.parse_directory(str(codebase_path))
        
        total_nodes = sum(len(r.nodes) for r in parse_results)
        total_files = len(parse_results)
        
        print(f"✓ Parsed {total_files} files, extracted {total_nodes} code nodes")
        
        # Build call graph
        call_edges = parser.build_call_graph(parse_results)
        print(f"✓ Built call graph with {len(call_edges)} edges")
        
    except Exception as e:
        print(f"✗ Parsing failed: {e}")
        parse_results = []
        call_edges = []
    
    # =========================================================================
    # Step 2: Analyze code quality
    # =========================================================================
    print_step(2, "Analyzing code quality...")
    
    try:
        from ingestion.code_analyzer import CodeAnalyzer
        
        analyzer = CodeAnalyzer()
        
        all_nodes = []
        for result in parse_results:
            all_nodes.extend(result.nodes)
        
        # Find hotspots
        hotspots = analyzer.get_complexity_hotspots(all_nodes, threshold=5)
        
        if hotspots:
            print(f"✓ Found {len(hotspots)} complexity hotspots:")
            for node, complexity in hotspots[:3]:
                print(f"  - {node.name} (complexity: {complexity})")
        else:
            print("✓ No significant complexity hotspots found")
            
    except Exception as e:
        print(f"✗ Analysis failed: {e}")
    
    # =========================================================================
    # Step 3: Build knowledge stores
    # =========================================================================
    print_step(3, "Building knowledge stores...")
    
    vector_store = None
    graph_store = None
    
    try:
        from knowledge.vector_store import VectorStore
        from knowledge.graph_store import CodeGraph
        
        settings = get_settings()
        settings.ensure_directories()
        
        # Initialize stores
        print("  Initializing LanceDB vector store...")
        vector_store = VectorStore()
        
        print("  Initializing KuzuDB graph store...")
        graph_store = CodeGraph()
        
        # Add nodes to stores
        if all_nodes:
            # Prioritize: modules first, then functions/classes
            from models import NodeType
            priority_order = {
                NodeType.MODULE: 0,
                NodeType.CLASS: 1, 
                NodeType.FUNCTION: 2,
                NodeType.METHOD: 3,
            }
            sorted_nodes = sorted(all_nodes, key=lambda n: priority_order.get(n.type, 4))
            
            # Index all nodes
            nodes_to_index = sorted_nodes  # No limit - index everything
            print(f"  Indexing {len(nodes_to_index)} nodes (all)...")
            
            # Clear old data first
            vector_store.clear()
            graph_store.clear()
            
            # Add to vector store
            added = vector_store.add_nodes(nodes_to_index)
            print(f"  ✓ Added {added} nodes to vector store")
            
            # Add to graph store
            graph_store.add_nodes_batch(nodes_to_index)
            
            for result in parse_results:
                graph_store.add_edges_batch(result.edges)
            graph_store.add_edges_batch(call_edges)
            
            print(f"  ✓ Graph store: {graph_store.count_nodes()} nodes, {graph_store.count_edges()} edges")
        
    except Exception as e:
        print(f"✗ Knowledge store setup failed: {e}")
        import traceback
        traceback.print_exc()
    
    # =========================================================================
    # Step 4: Extract Codebase DNA
    # =========================================================================
    print_step(4, "Extracting Codebase DNA...")
    
    dna = None
    try:
        from enhanced.codebase_dna import CodebaseDNAExtractor
        
        extractor = CodebaseDNAExtractor()
        dna = extractor.extract(all_nodes if all_nodes else [])
        
        print(f"✓ Architecture: {dna.architecture_type}")
        print(f"✓ Languages: {', '.join(f'{k} ({v*100:.0f}%)' for k, v in dna.languages.items())}")
        print(f"✓ Frameworks: {', '.join(dna.frameworks) if dna.frameworks else 'None detected'}")
        print(f"✓ Patterns: {', '.join(dna.design_patterns) if dna.design_patterns else 'None detected'}")
        
    except Exception as e:
        print(f"✗ DNA extraction failed: {e}")
    
    # =========================================================================
    # Step 5: Route and search
    # =========================================================================
    print_step(5, "Routing query and searching...")
    
    try:
        from retrieval.router import QueryRouter
        from retrieval.hybrid_retriever import HybridRetriever
        
        # Route query
        router = QueryRouter(use_llm=True)
        routing = router.route(args.query)
        
        print(f"✓ Intent: {routing.intent.value}")
        print(f"✓ Strategy: {routing.primary_strategy.value}")
        print(f"✓ Confidence: {routing.confidence:.2f}")
        
        if routing.extracted_entities:
            print(f"✓ Entities: {', '.join(routing.extracted_entities.keys())}")
        
        # Search
        if vector_store:
            # Direct vector search test
            print(f"\n  Testing direct vector search...")
            direct_results = vector_store.search(args.query, limit=5)
            print(f"  Direct vector results: {len(direct_results)}")
            
            if direct_results:
                for i, r in enumerate(direct_results[:3], 1):
                    print(f"    {i}. {r.name} (score: {r.score:.3f})")
            
            retriever = HybridRetriever(
                vector_store=vector_store,
                graph_store=graph_store
            )
            
            results = retriever.hybrid_search(
                args.query,
                list(routing.extracted_entities.keys())
            )
            
            print(f"\n✓ Found {len(results.results)} results in {results.retrieval_time_ms:.2f}ms")
            
            for i, r in enumerate(results.results[:3], 1):
                print(f"\n  {i}. {r.name} ({r.file_path})")
                print(f"     Score: {r.score:.3f}")
                print(f"     Preview: {r.content[:100]}...")
        
    except Exception as e:
        print(f"✗ Search failed: {e}")
        import traceback
        traceback.print_exc()
        results = None
    
    # =========================================================================
    # Step 6: Check uncertainty
    # =========================================================================
    print_step(6, "Analyzing uncertainty...")
    
    try:
        from enhanced.uncertainty import UncertaintyDetector
        
        detector = UncertaintyDetector()
        
        if results:
            analysis = detector.analyze(args.query, results, total_nodes)
        else:
            analysis = detector.analyze(args.query)
        
        print(f"✓ Confidence: {analysis.confidence.overall*100:.0f}%")
        print(f"✓ Recommendation: {analysis.proceed_recommendation}")
        
        if analysis.clarification_questions:
            print("\n  Suggested clarifications:")
            for q in analysis.clarification_questions[:2]:
                print(f"  - {q}")
        
    except Exception as e:
        print(f"✗ Uncertainty analysis failed: {e}")
    
    # =========================================================================
    # Step 7: Compile and generate answer
    # =========================================================================
    print_step(7, "Generating answer...")
    
    try:
        from orchestration.agents import AgentOrchestrator
        
        orchestrator = AgentOrchestrator(
            retriever=retriever if vector_store else None
        )
        
        result = orchestrator.execute(
            query=args.query,
            intent=routing.intent if routing else QueryIntent.GENERAL,
            entities=list(routing.extracted_entities.keys()) if routing else []
        )
        
        print("\n" + "="*60)
        print("ANSWER:")
        print("="*60)
        print(result["answer"])
        print("\n" + "="*60)
        print(f"Completed in {result['total_steps']} agent steps")
        
    except Exception as e:
        print(f"✗ Answer generation failed: {e}")
        import traceback
        traceback.print_exc()
    
    print_header("Demo Complete")


if __name__ == "__main__":
    main()
