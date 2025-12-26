"""
Prepare Codebase Context for Multi-Agent System.

Complete pipeline to create context for agents:
1. Parse codebase (AST)
2. Create Vector Store (semantic search)
3. Create Graph Store (relationships)
4. Create Hierarchical Index (2-tier search)
5. Generate Summaries (project → module → file)
6. Save everything for ContextOSFacade

Usage:
    python prepare_context.py <codebase_path>
    python prepare_context.py "e:/MyProject" --output ".context-os"
"""

import sys
import time
import argparse
from pathlib import Path

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

# Add context-os to path
CONTEXT_OS_PATH = Path(__file__).parent.parent.parent / "context-os" / "src"
sys.path.insert(0, str(CONTEXT_OS_PATH))


def prepare_context(
    codebase_path: str,
    output_path: str = None,
    extensions: list = None,
    generate_summaries: bool = True
):
    """
    Prepare complete context for agents.
    
    Args:
        codebase_path: Path to codebase
        output_path: Where to store context (default: codebase/.context-os)
        extensions: File extensions to parse
        generate_summaries: Generate LLM summaries
    """
    codebase = Path(codebase_path).resolve()
    output = Path(output_path).resolve() if output_path else codebase / ".context-os"
    extensions = extensions or ['.py', '.js', '.jsx', '.ts', '.tsx', '.go', '.java']
    
    print("="*60)
    print("🚀 PREPARE CODEBASE CONTEXT")
    print("="*60)
    print(f"📂 Codebase: {codebase}")
    print(f"📁 Output: {output}")
    print(f"📝 Extensions: {extensions}")
    print(f"📊 Generate Summaries: {generate_summaries}")
    print("="*60)
    
    total_start = time.time()
    output.mkdir(parents=True, exist_ok=True)
    
    # Import components
    try:
        from ingestion import ASTParser
        from knowledge import VectorStore, CodeGraph, HierarchicalIndex, HierarchicalSummaryCache
        from embeddings import create_embedder
        from llm import create_llm
        print("✅ Context OS components loaded")
    except ImportError as e:
        print(f"❌ Failed to import: {e}")
        return False
    
    # ========== STEP 1: Parse Codebase ==========
    print("\n" + "="*40)
    print("📋 STEP 1/5: Parsing Codebase")
    print("="*40)
    
    start = time.time()
    parser = ASTParser()
    
    all_nodes = []
    all_edges = []
    file_count = 0
    
    # If no files found with given extensions, try to auto-detect
    test_count = sum(1 for ext in extensions for _ in codebase.glob(f"**/*{ext}"))
    if test_count == 0:
        print(f"   ⚠️ No {extensions} files found, auto-detecting...")
        # Try common extensions
        for try_ext in ['.go', '.py', '.js', '.ts', '.java']:
            test = list(codebase.glob(f"**/*{try_ext}"))
            if len(test) > 0:
                extensions = [try_ext]
                print(f"   ✅ Found {len(test)} {try_ext} files")
                break
    
    for ext in extensions:
        for file_path in codebase.glob(f"**/*{ext}"):
            # Skip hidden folders
            if any(part.startswith('.') for part in file_path.parts):
                continue
            if '__pycache__' in str(file_path) or 'node_modules' in str(file_path):
                continue
            
            try:
                result = parser.parse_file(str(file_path))
                if result.success:
                    all_nodes.extend(result.nodes)
                    all_edges.extend(result.edges)
                file_count += 1
                
                if file_count % 20 == 0:
                    print(f"   Parsed {file_count} files, {len(all_nodes)} nodes...")
            except Exception as e:
                print(f"   ⚠️ Failed: {file_path.name}: {e}")
    
    print(f"✅ Parsed {file_count} files")
    print(f"   → {len(all_nodes)} code nodes")
    print(f"   → {len(all_edges)} edges")
    print(f"   ({time.time()-start:.1f}s)")
    
    if not all_nodes:
        print("❌ No code nodes found!")
        return False
    
    # ========== STEP 2: Create Embedder ==========
    print("\n" + "="*40)
    print("🧠 STEP 2/5: Initializing Embedder")
    print("="*40)
    
    start = time.time()
    embedder = create_embedder()
    print(f"✅ Embedder ready: {embedder.__class__.__name__}")
    print(f"   ({time.time()-start:.1f}s)")
    
    # ========== STEP 3: Create Vector Store ==========
    print("\n" + "="*40)
    print("🔍 STEP 3/5: Creating Vector Store")
    print("="*40)
    
    start = time.time()
    vector_path = output / "vectors"
    vector_path.mkdir(exist_ok=True)
    
    vector_store = VectorStore(
        db_path=str(vector_path),
        embedder=embedder
    )
    
    # Batch insert
    batch_size = 50
    for i in range(0, len(all_nodes), batch_size):
        batch = all_nodes[i:i+batch_size]
        vector_store.add_nodes(batch)
        if (i + batch_size) % 100 == 0:
            print(f"   Indexed {min(i+batch_size, len(all_nodes))}/{len(all_nodes)} nodes...")
    
    print(f"✅ Vector Store ready: {len(all_nodes)} nodes")
    print(f"   ({time.time()-start:.1f}s)")
    
    # ========== STEP 4: Create Graph Store ==========
    print("\n" + "="*40)
    print("🔗 STEP 4/5: Creating Graph Store")
    print("="*40)
    
    start = time.time()
    graph_path = output / "graph"
    graph_path.mkdir(exist_ok=True)
    
    try:
        graph = CodeGraph(str(graph_path))
        node_count = graph.add_nodes_batch(all_nodes)
        edge_count = graph.add_edges_batch(all_edges) if all_edges else 0
        
        print(f"✅ Graph Store ready")
        print(f"   → {node_count} nodes")
        print(f"   → {edge_count} edges")
        print(f"   ({time.time()-start:.1f}s)")
    except Exception as e:
        print(f"⚠️ Graph Store failed: {e}")
    
    # ========== STEP 5: Create Hierarchical Index ==========
    print("\n" + "="*40)
    print("📊 STEP 5/5: Creating Hierarchical Index")
    print("="*40)
    
    start = time.time()
    index_path = output / "indices"
    index_path.mkdir(exist_ok=True)
    
    try:
        hier_index = HierarchicalIndex(
            str(index_path),
            embedder=embedder
        )
        hier_index.build(all_nodes, embedder=embedder, show_progress=True)
        
        stats = hier_index.get_stats()
        print(f"✅ Hierarchical Index ready")
        print(f"   → {stats.get('module_count', 0)} modules")
        print(f"   → {stats.get('total_nodes', 0)} nodes indexed")
        print(f"   ({time.time()-start:.1f}s)")
    except Exception as e:
        print(f"⚠️ Hierarchical Index failed: {e}")
    
    # ========== OPTIONAL: Generate Summaries ==========
    if generate_summaries:
        print("\n" + "="*40)
        print("📝 BONUS: Generating Summaries (Project + Module only)")
        print("="*40)
        print("   ℹ️ Files/Functions will be summarized on-demand by agents")
        
        start = time.time()
        cache_path = output / "cache"
        cache_path.mkdir(exist_ok=True)
        
        try:
            from llm import create_llm
            from knowledge import HierarchicalSummaryCache
            from knowledge.summary_cache import CachedSummary
            
            llm = create_llm()
            summary_cache = HierarchicalSummaryCache(str(cache_path))
            
            print(f"   LLM: {llm.provider_name}")
            
            # Group nodes by module (directory)
            modules = {}
            for node in all_nodes:
                try:
                    rel_dir = Path(node.file_path).parent.relative_to(codebase)
                    module = str(rel_dir) if str(rel_dir) != "." else "root"
                except Exception:
                    module = Path(node.file_path).parent.name or "root"
                
                if module not in modules:
                    modules[module] = {"nodes": [], "files": set()}
                modules[module]["nodes"].append(node)
                modules[module]["files"].add(node.file_path)
            
            print(f"   Found {len(modules)} modules")
            
            # Generate MODULE summaries
            module_summaries = []
            for module_name, data in modules.items():
                nodes = data["nodes"]
                files = data["files"]
                
                # Build content for LLM
                content = f"Module: {module_name}\n"
                content += f"Files: {len(files)}\n"
                content += f"Functions/Classes: {len(nodes)}\n\n"
                content += "Key items:\n"
                for node in nodes[:10]:
                    content += f"- {node.type.value}: {node.name}\n"
                
                try:
                    summary_text = llm.generate(
                        f"Summarize this code module in 2-3 sentences:\n\n{content}",
                        max_tokens=200
                    )
                    
                    summary_cache.put("module", module_name, CachedSummary(
                        id=f"module:{module_name}",
                        level="module",
                        name=module_name,
                        content=summary_text
                    ))
                    module_summaries.append({"name": module_name, "summary": summary_text})
                    print(f"   ✅ {module_name}: {len(nodes)} nodes")
                except Exception as e:
                    print(f"   ⚠️ {module_name}: {e}")
            
            # Generate PROJECT summary from module summaries
            print(f"\n   Generating project summary...")
            project_content = f"Project: {codebase.name}\n"
            project_content += f"Total files: {file_count}\n"
            project_content += f"Total nodes: {len(all_nodes)}\n"
            project_content += f"Modules: {len(modules)}\n\n"
            for mod in module_summaries[:10]:
                project_content += f"- {mod['name']}: {mod['summary'][:100]}\n"
            
            try:
                project_summary = llm.generate(
                    f"Summarize this codebase in 3-4 sentences:\n\n{project_content}",
                    max_tokens=300
                )
                
                summary_cache.put("project", "", CachedSummary(
                    id="project",
                    level="project",
                    name=codebase.name,
                    content=project_summary
                ))
                print(f"   ✅ Project summary generated")
            except Exception as e:
                print(f"   ⚠️ Project summary failed: {e}")
            
            # IMPORTANT: Flush modules to disk
            summary_cache.flush()
            
            print(f"\n✅ Summaries generated ({time.time()-start:.1f}s)")
            print(f"   → Project: 1")
            print(f"   → Modules: {len(module_summaries)}")
            print(f"   → Files: (on-demand)")
            print(f"   → Functions: (on-demand)")
            
        except Exception as e:
            print(f"⚠️ Summary generation failed: {e}")
            print("   (Agents will use basic summaries instead)")
    
    # ========== DONE ==========
    total_time = time.time() - total_start
    
    print("\n" + "="*60)
    print("🎉 CONTEXT PREPARATION COMPLETE!")
    print("="*60)
    print(f"📂 Codebase: {codebase}")
    print(f"📁 Output: {output}")
    print(f"⏱️ Total time: {total_time:.1f}s")
    print()
    print("📋 Created:")
    print(f"   ├── vectors/     (semantic search)")
    print(f"   ├── graph/       (code relationships)")
    print(f"   ├── indices/     (hierarchical index)")
    print(f"   └── cache/       (summaries)")
    print()
    print("🚀 Now you can use agents:")
    print(f'   facade = ContextOSFacade("{codebase}", "{output}")')
    print(f'   pm = PMAgent(facade=facade)')
    print(f'   result = pm.run("Add feature X")')
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Prepare codebase context for Multi-Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python prepare_context.py "e:/MyProject"
    python prepare_context.py "e:/MyProject" --no-summaries
    python prepare_context.py "e:/MyProject" -e .py .js .ts
"""
    )
    parser.add_argument(
        "codebase",
        help="Path to codebase to prepare"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: codebase/.context-os)"
    )
    parser.add_argument(
        "--extensions", "-e",
        nargs="+",
        default=None,
        help="File extensions to parse"
    )
    parser.add_argument(
        "--no-summaries",
        action="store_true",
        help="Skip LLM summary generation"
    )
    
    args = parser.parse_args()
    
    success = prepare_context(
        args.codebase,
        args.output,
        args.extensions,
        generate_summaries=not args.no_summaries
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
