"""
Visualize .context-os directory structure.

Shows what's inside the context store with detailed file listings.
"""

import sys
import json
from pathlib import Path

def visualize_context(context_path: str, show_details: bool = True):
    """Visualize .context-os directory with file details."""
    ctx = Path(context_path)
    
    if not ctx.exists():
        print(f"❌ Not found: {ctx}")
        return
    
    print("="*70)
    print(f"📂 Context OS Store: {ctx}")
    print("="*70)
    
    # ========== VECTORS ==========
    vectors = ctx / "vectors"
    if vectors.exists():
        total_size = sum(f.stat().st_size for f in vectors.rglob("*") if f.is_file())
        print(f"\n🔍 vectors/ (Semantic Search) - {total_size / 1024 / 1024:.2f} MB")
        print(f"   └── Format: LanceDB vector database")
        
        if show_details:
            for f in sorted(vectors.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(vectors)
                    size = f.stat().st_size / 1024
                    print(f"       ├── {rel} ({size:.1f} KB)")
    else:
        print(f"\n❌ vectors/ - KHÔNG CÓ")
    
    # ========== GRAPH ==========
    graph = ctx / "graph"
    if graph.exists():
        total_size = sum(f.stat().st_size for f in graph.rglob("*") if f.is_file())
        print(f"\n🔗 graph/ (Code Relationships) - {total_size / 1024 / 1024:.2f} MB")
        print(f"   └── Format: KuzuDB graph database")
        
        if show_details:
            for f in sorted(graph.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(graph)
                    size = f.stat().st_size / 1024
                    print(f"       ├── {rel} ({size:.1f} KB)")
    else:
        print(f"\n❌ graph/ - KHÔNG CÓ")
    
    # ========== INDICES ==========
    indices = ctx / "indices"
    if indices.exists():
        total_size = sum(f.stat().st_size for f in indices.rglob("*") if f.is_file())
        print(f"\n📊 indices/ (Hierarchical Index) - {total_size / 1024 / 1024:.2f} MB")
        
        # Show metadata
        meta_file = indices / "metadata.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text())
                modules = meta.get("modules", {})
                print(f"   ├── Modules: {len(modules)}")
                for name, info in modules.items():
                    node_count = info.get("node_count", 0)
                    file_count = info.get("file_count", 0)
                    print(f"   │   ├── {name}: {node_count} nodes, {file_count} files")
            except Exception as e:
                print(f"   ├── metadata.json (error: {e})")
        
        if show_details:
            print(f"   └── Files:")
            for f in sorted(indices.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(indices)
                    size = f.stat().st_size / 1024
                    print(f"       ├── {rel} ({size:.1f} KB)")
    else:
        print(f"\n❌ indices/ - KHÔNG CÓ")
    
    # ========== CACHE (Summaries) ==========
    cache = ctx / "cache"
    if cache.exists():
        total_size = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file())
        print(f"\n📝 cache/ (Summaries) - {total_size / 1024:.2f} KB")
        
        # Project summary
        project_file = cache / "project.json"
        if project_file.exists():
            try:
                data = json.loads(project_file.read_text())
                name = data.get("name", "unknown")
                content = data.get("content", "")[:150].replace("\n", " ")
                print(f"   ├── 🏢 project.json")
                print(f"   │   ├── name: {name}")
                print(f"   │   └── content: \"{content}...\"")
            except:
                print(f"   ├── project.json (parse error)")
        
        # Modules
        modules_dir = cache / "modules"
        if modules_dir.exists():
            files = list(modules_dir.glob("*.json"))
            print(f"   ├── 📦 modules/ ({len(files)} files)")
            for f in files[:10]:
                print(f"   │   ├── {f.name}")
        
        # Files
        files_dir = cache / "files"
        if files_dir.exists():
            files = list(files_dir.glob("*.json"))
            print(f"   ├── 📄 files/ ({len(files)} files)")
            for f in files[:10]:
                print(f"   │   ├── {f.name}")
            if len(files) > 10:
                print(f"   │   └── ... +{len(files)-10} more")
        
        # Functions
        funcs_dir = cache / "functions"
        if funcs_dir.exists():
            files = list(funcs_dir.glob("*.json"))
            print(f"   └── 🔧 functions/ ({len(files)} files)")
            for f in files[:10]:
                print(f"       ├── {f.name}")
            if len(files) > 10:
                print(f"       └── ... +{len(files)-10} more")
        
        # Show all files in cache root
        root_files = [f for f in cache.iterdir() if f.is_file()]
        if root_files and not project_file.exists():
            print(f"   └── Root files:")
            for f in root_files:
                print(f"       ├── {f.name}")
    else:
        print(f"\n❌ cache/ - KHÔNG CÓ")
    
    # ========== SUMMARY ==========
    print("\n" + "="*70)
    print("📋 TỔNG KẾT")
    print("="*70)
    
    total = sum(f.stat().st_size for f in ctx.rglob("*") if f.is_file())
    print(f"   📦 Tổng dung lượng: {total / 1024 / 1024:.2f} MB")
    
    # Check completeness
    has_vectors = (ctx / "vectors").exists()
    has_graph = (ctx / "graph").exists()
    has_indices = (ctx / "indices").exists()
    has_cache = (ctx / "cache").exists()
    has_project = (ctx / "cache" / "project.json").exists()
    
    print(f"\n   ✅ vectors/  : {'CÓ' if has_vectors else '❌ THIẾU'}")
    print(f"   ✅ graph/    : {'CÓ' if has_graph else '❌ THIẾU'}")
    print(f"   ✅ indices/  : {'CÓ' if has_indices else '❌ THIẾU'}")
    print(f"   ✅ cache/    : {'CÓ' if has_cache else '❌ THIẾU'}")
    print(f"   ✅ project   : {'CÓ' if has_project else '❌ THIẾU'}")
    
    if all([has_vectors, has_indices, has_project]):
        print(f"\n   🎉 Context sẵn sàng cho agents!")
    else:
        print(f"\n   ⚠️ Chạy: python prepare_context.py <codebase>")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Visualize .context-os")
    parser.add_argument("path", nargs="?", help="Path to .context-os")
    parser.add_argument("--no-details", action="store_true", help="Hide file details")
    
    args = parser.parse_args()
    
    if args.path:
        ctx_path = args.path
    else:
        ctx_path = str(Path(__file__).parent.parent.parent / "context-os" / ".context-os")
    
    visualize_context(ctx_path, show_details=not args.no_details)


if __name__ == "__main__":
    main()
