"""
Git Tracker - Detects file changes using git diff.

Enables incremental indexing by tracking which files have changed.
"""

import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
import hashlib


class ChangeType(Enum):
    """Type of file change."""
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


@dataclass
class FileChange:
    """Represents a change to a file."""
    file_path: str
    change_type: ChangeType
    old_path: Optional[str] = None  # For renames


@dataclass
class ChangeSet:
    """Set of changes detected."""
    added: List[str] = field(default_factory=list)
    modified: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)
    renamed: List[tuple] = field(default_factory=list)  # (old_path, new_path)
    
    @property
    def all_changed(self) -> List[str]:
        """Get all files that need processing."""
        return self.added + self.modified + [new for _, new in self.renamed]
    
    @property
    def all_removed(self) -> List[str]:
        """Get all files that need removal from index."""
        return self.deleted + [old for old, _ in self.renamed]
    
    @property
    def total(self) -> int:
        return len(self.added) + len(self.modified) + len(self.deleted) + len(self.renamed)
    
    def __bool__(self):
        return self.total > 0


class GitTracker:
    """
    Tracks file changes using git.
    
    Features:
    - Detect changes via git diff
    - Track last indexed commit
    - Fallback to file timestamps for non-git repos
    """
    
    # Supported file extensions for tracking
    TRACKED_EXTENSIONS = {'.py', '.js', '.jsx', '.ts', '.tsx', '.go', '.java'}
    
    def __init__(self, repo_path: str):
        """
        Initialize git tracker.
        
        Args:
            repo_path: Path to the repository root
        """
        self.repo_path = Path(repo_path).resolve()
        self._is_git_repo = self._check_git_repo()
    
    def _check_git_repo(self) -> bool:
        """Check if the path is a git repository."""
        try:
            result = subprocess.run(
                ['git', 'rev-parse', '--git-dir'],
                cwd=self.repo_path,
                capture_output=True,
                text=True
            )
            return result.returncode == 0
        except Exception:
            return False
    
    @property
    def is_git_repo(self) -> bool:
        return self._is_git_repo
    
    def get_current_commit(self) -> Optional[str]:
        """Get the current HEAD commit hash."""
        if not self._is_git_repo:
            return None
        
        try:
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'],
                cwd=self.repo_path,
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None
    
    def get_changed_files(
        self, 
        since: Optional[str] = None,
        until: Optional[str] = None
    ) -> ChangeSet:
        """
        Get files changed between two commits.
        
        Args:
            since: Starting commit (default: last indexed or initial commit)
            until: Ending commit (default: HEAD)
            
        Returns:
            ChangeSet with categorized file changes
        """
        if not self._is_git_repo:
            return self._get_all_files_as_added()
        
        # Default to HEAD
        until = until or 'HEAD'
        
        # If no since, get all tracked files as "added"
        if not since:
            return self._get_all_tracked_files()
        
        try:
            # Get diff with name-status format
            result = subprocess.run(
                ['git', 'diff', '--name-status', since, until],
                cwd=self.repo_path,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                return ChangeSet()
            
            return self._parse_diff_output(result.stdout)
            
        except Exception:
            return ChangeSet()
    
    def _parse_diff_output(self, output: str) -> ChangeSet:
        """Parse git diff --name-status output."""
        changes = ChangeSet()
        
        for line in output.strip().split('\n'):
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            
            status = parts[0][0]  # First char of status
            file_path = parts[1]
            
            # Check if it's a tracked extension
            if not self._is_tracked_file(file_path):
                continue
            
            if status == 'A':
                changes.added.append(file_path)
            elif status == 'M':
                changes.modified.append(file_path)
            elif status == 'D':
                changes.deleted.append(file_path)
            elif status == 'R':
                # Renamed: R100\told_path\tnew_path
                if len(parts) >= 3:
                    old_path = parts[1]
                    new_path = parts[2]
                    if self._is_tracked_file(new_path):
                        changes.renamed.append((old_path, new_path))
        
        return changes
    
    def _get_all_tracked_files(self) -> ChangeSet:
        """Get all tracked files as added (for initial index)."""
        try:
            result = subprocess.run(
                ['git', 'ls-files'],
                cwd=self.repo_path,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                return ChangeSet()
            
            added = [
                f for f in result.stdout.strip().split('\n')
                if f and self._is_tracked_file(f)
            ]
            
            return ChangeSet(added=added)
            
        except Exception:
            return ChangeSet()
    
    def _get_all_files_as_added(self) -> ChangeSet:
        """Get all files in directory as added (non-git fallback)."""
        added = []
        
        for ext in self.TRACKED_EXTENSIONS:
            for file_path in self.repo_path.rglob(f'*{ext}'):
                # Skip common non-source directories
                if any(part.startswith('.') or part in ('node_modules', '__pycache__', 'venv')
                       for part in file_path.parts):
                    continue
                
                rel_path = file_path.relative_to(self.repo_path)
                added.append(str(rel_path))
        
        return ChangeSet(added=added)
    
    def _is_tracked_file(self, file_path: str) -> bool:
        """Check if file has a tracked extension."""
        return Path(file_path).suffix.lower() in self.TRACKED_EXTENSIONS
    
    def get_file_content_hash(self, file_path: str) -> Optional[str]:
        """
        Get content hash for a file.
        
        Args:
            file_path: Relative path to file
            
        Returns:
            MD5 hash of file content
        """
        full_path = self.repo_path / file_path
        
        if not full_path.exists():
            return None
        
        try:
            content = full_path.read_bytes()
            return hashlib.md5(content).hexdigest()
        except Exception:
            return None
    
    def get_changed_since_hashes(
        self, 
        file_hashes: Dict[str, str]
    ) -> ChangeSet:
        """
        Detect changes by comparing content hashes.
        
        Fallback method for non-git repos or when git history is not available.
        
        Args:
            file_hashes: Dict of file_path -> content_hash from last index
            
        Returns:
            ChangeSet with detected changes
        """
        changes = ChangeSet()
        current_files: Set[str] = set()
        
        # Scan all files
        for ext in self.TRACKED_EXTENSIONS:
            for file_path in self.repo_path.rglob(f'*{ext}'):
                # Skip non-source directories
                if any(part.startswith('.') or part in ('node_modules', '__pycache__', 'venv')
                       for part in file_path.parts):
                    continue
                
                rel_path = str(file_path.relative_to(self.repo_path))
                current_files.add(rel_path)
                
                current_hash = self.get_file_content_hash(rel_path)
                
                if rel_path not in file_hashes:
                    # New file
                    changes.added.append(rel_path)
                elif file_hashes[rel_path] != current_hash:
                    # Modified file
                    changes.modified.append(rel_path)
        
        # Find deleted files
        for old_path in file_hashes:
            if old_path not in current_files:
                changes.deleted.append(old_path)
        
        return changes
