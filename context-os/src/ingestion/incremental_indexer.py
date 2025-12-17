"""
Incremental Indexer - Efficiently indexes only changed files.

Uses git diff to detect changes and selectively update the index.
"""

import time
from pathlib import Path
from typing import Optional, List

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.ast_parser import ASTParser
from ingestion.git_tracker import GitTracker, ChangeSet
from ingestion.index_state import IndexState, IndexReport
from config import get_settings


class IncrementalIndexer:
    """
    Orchestrates incremental indexing of a codebase.
    
    Features:
    - Git-based change detection
    - Selective parsing and indexing
    - State persistence across runs
    - Full reindex capability
    """
    
    STATE_FILE = ".context-os-state.json"
    
    def __init__(
        self,
        codebase_path: str,
        vector_store: Optional["VectorStore"] = None,
        graph_store: Optional["CodeGraph"] = None,
        parser: Optional[ASTParser] = None
    ):
        """
        Initialize the incremental indexer.
        
        Args:
            codebase_path: Path to the codebase root
            vector_store: VectorStore instance
            graph_store: CodeGraph instance
            parser: ASTParser instance
        """
        self.codebase_path = Path(codebase_path).resolve()
        self.parser = parser or ASTParser()
        self.vector_store = vector_store
        self.graph_store = graph_store
        
        # Initialize git tracker
        self.git_tracker = GitTracker(str(self.codebase_path))
        
        # Load or create state
        settings = get_settings()
        self.state_path = settings.data_dir / self.STATE_FILE
        self.state = IndexState.load(self.state_path)
    
    def index_changes(self, force_full: bool = False) -> IndexReport:
        """
        Index only files that have changed since last run.
        
        Args:
            force_full: Force full reindex
            
        Returns:
            IndexReport with indexing statistics
        """
        start_time = time.time()
        report = IndexReport()
        
        # Determine what changed
        if force_full or not self.state.last_commit:
            print("Performing full index...")
            changes = self.git_tracker.get_changed_files()  # All files
            is_full = True
        else:
            print(f"Checking changes since {self.state.last_commit[:8]}...")
            changes = self.git_tracker.get_changed_files(since=self.state.last_commit)
            is_full = False
        
        if not changes:
            print("No changes detected.")
            report.duration_seconds = time.time() - start_time
            return report
        
        print(f"Found: {len(changes.added)} added, {len(changes.modified)} modified, "
              f"{len(changes.deleted)} deleted files")
        
        report.added = len(changes.added)
        report.modified = len(changes.modified)
        report.deleted = len(changes.deleted)
        
        # 1. Remove old data for modified/deleted files
        files_to_remove = changes.all_removed + changes.modified
        if files_to_remove and not is_full:
            print(f"Removing {len(files_to_remove)} stale entries...")
            for file_path in files_to_remove:
                self._remove_file_from_index(file_path)
                self.state.remove_file(file_path)
        
        # 2. Parse and index new/modified files
        files_to_index = changes.all_changed
        if files_to_index:
            print(f"Indexing {len(files_to_index)} files...")
            
            # Use parallel parsing for better performance
            use_parallel = len(files_to_index) >= 10
            
            if use_parallel:
                # Parse files in parallel using ThreadPoolExecutor
                from concurrent.futures import ThreadPoolExecutor, as_completed
                import multiprocessing
                
                max_workers = min(multiprocessing.cpu_count(), len(files_to_index))
                parse_results = []
                
                full_paths = [str(self.codebase_path / fp) for fp in files_to_index]
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_path = {
                        executor.submit(self.parser.parse_file, path): (path, files_to_index[i])
                        for i, path in enumerate(full_paths)
                    }
                    
                    for future in as_completed(future_to_path):
                        full_path, rel_path = future_to_path[future]
                        try:
                            result = future.result()
                            parse_results.append((result, rel_path))
                        except Exception as e:
                            print(f"  Error parsing {rel_path}: {e}")
                            report.errors += 1
                
                # Batch insert all nodes and edges
                all_nodes = []
                all_edges = []
                
                for result, rel_path in parse_results:
                    if result.success and result.nodes:
                        all_nodes.extend(result.nodes)
                        all_edges.extend(result.edges)
                        report.nodes_added += len(result.nodes)
                        report.edges_added += len(result.edges)
                        
                        # Update state
                        content_hash = self.git_tracker.get_file_content_hash(rel_path)
                        if content_hash:
                            self.state.add_file(rel_path, content_hash)
                
                # Batch insert to stores
                if all_nodes:
                    if self.vector_store:
                        self.vector_store.add_nodes(all_nodes)
                    if self.graph_store:
                        self.graph_store.add_nodes_batch(all_nodes)
                        self.graph_store.add_edges_batch(all_edges)
                
                print(f"  Indexed {len(parse_results)} files (parallel)")
            else:
                # Sequential parsing for small number of files
                for i, file_path in enumerate(files_to_index, 1):
                    try:
                        full_path = str(self.codebase_path / file_path)
                        result = self.parser.parse_file(full_path)
                        
                        if result.success and result.nodes:
                            # Add to vector store
                            if self.vector_store:
                                self.vector_store.add_nodes(result.nodes)
                            
                            # Add to graph store
                            if self.graph_store:
                                self.graph_store.add_nodes_batch(result.nodes)
                                self.graph_store.add_edges_batch(result.edges)
                            
                            report.nodes_added += len(result.nodes)
                            report.edges_added += len(result.edges)
                            
                            # Update state
                            content_hash = self.git_tracker.get_file_content_hash(file_path)
                            if content_hash:
                                self.state.add_file(file_path, content_hash)
                        
                        # Progress
                        if i % 10 == 0 or i == len(files_to_index):
                            print(f"  Indexed {i}/{len(files_to_index)} files...")
                            
                    except Exception as e:
                        print(f"  Error indexing {file_path}: {e}")
                        report.errors += 1
        
        # 3. Update and save state
        current_commit = self.git_tracker.get_current_commit()
        if current_commit:
            self.state.last_commit = current_commit
        
        self.state.update_timestamp()
        self.state.total_nodes = self.vector_store.count() if self.vector_store else 0
        self.state.total_edges = self.graph_store.count_edges() if self.graph_store else 0
        self.state.save(self.state_path)
        
        report.duration_seconds = time.time() - start_time
        print(f"\n{report}")
        
        return report
    
    def full_reindex(self) -> IndexReport:
        """
        Perform a complete reindex of the codebase.
        
        Returns:
            IndexReport with indexing statistics
        """
        print("Clearing existing index...")
        
        # Clear stores
        if self.vector_store:
            self.vector_store.clear()
        if self.graph_store:
            self.graph_store.clear()
        
        # Clear state
        self.state.clear()
        
        # Index everything
        return self.index_changes(force_full=True)
    
    def _remove_file_from_index(self, file_path: str) -> None:
        """Remove a file's data from all stores."""
        full_path = str(self.codebase_path / file_path)
        
        if self.vector_store:
            self.vector_store.delete_by_file(full_path)
        
        if self.graph_store:
            self.graph_store.delete_by_file(full_path)
    
    def get_status(self) -> dict:
        """Get current indexing status."""
        return {
            "codebase": str(self.codebase_path),
            "is_git_repo": self.git_tracker.is_git_repo,
            "last_commit": self.state.last_commit,
            "last_indexed": self.state.last_indexed_at,
            "indexed_files": len(self.state.indexed_files),
            "total_nodes": self.state.total_nodes,
            "total_edges": self.state.total_edges
        }
    
    def check_needs_update(self) -> bool:
        """Check if the index needs updating."""
        if not self.state.last_commit:
            return True  # Never indexed
        
        current = self.git_tracker.get_current_commit()
        if not current:
            return False  # Can't determine
        
        return current != self.state.last_commit
