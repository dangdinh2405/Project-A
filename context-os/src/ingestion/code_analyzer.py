"""
Static code analyzer for quality metrics.

Provides complexity analysis, code smell detection, and security pattern matching.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, CodeQualityMetrics, NodeType

try:
    from radon.complexity import cc_visit
    from radon.metrics import mi_visit
    RADON_AVAILABLE = True
except ImportError:
    RADON_AVAILABLE = False


# Security patterns to detect
SECURITY_PATTERNS = {
    "sql_injection": [
        r'execute\s*\(\s*["\'].*%s',
        r'execute\s*\(\s*f["\']',
        r'cursor\.execute\s*\(\s*[^,]+\+',
    ],
    "hardcoded_secret": [
        r'password\s*=\s*["\'][^"\']+["\']',
        r'api_key\s*=\s*["\'][^"\']+["\']',
        r'secret\s*=\s*["\'][^"\']+["\']',
        r'token\s*=\s*["\'][A-Za-z0-9_-]{20,}["\']',
    ],
    "command_injection": [
        r'os\.system\s*\(',
        r'subprocess\.call\s*\([^,]+\+',
        r'eval\s*\(',
        r'exec\s*\(',
    ],
    "path_traversal": [
        r'open\s*\([^,]+\+',
        r'Path\s*\([^)]+\+',
    ],
}

# Code smell patterns
CODE_SMELL_PATTERNS = {
    "long_method": {"threshold": 50, "description": "Method exceeds 50 lines"},
    "deep_nesting": {"threshold": 4, "description": "Nesting depth exceeds 4 levels"},
    "too_many_params": {"threshold": 5, "description": "Function has more than 5 parameters"},
    "magic_number": {"pattern": r'\b(?<!["\'])\d{2,}(?!["\'])\b', "description": "Magic number detected"},
    "todo_fixme": {"pattern": r'#\s*(TODO|FIXME|XXX|HACK)', "description": "TODO/FIXME comment found"},
}


@dataclass
class SecurityIssue:
    """Represents a detected security issue."""
    issue_type: str
    severity: str  # high, medium, low
    line_number: int
    description: str
    pattern_matched: str


@dataclass
class CodeSmell:
    """Represents a detected code smell."""
    smell_type: str
    line_number: int
    description: str
    suggestion: str = ""


@dataclass
class AnalysisResult:
    """Complete analysis result for a file or code node."""
    file_path: str
    metrics: CodeQualityMetrics
    security_issues: List[SecurityIssue] = field(default_factory=list)
    code_smells: List[CodeSmell] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None


class CodeAnalyzer:
    """
    Static code analyzer for quality and security.
    
    Analyzes Python code for:
    - Cyclomatic and cognitive complexity
    - Code smells (long methods, deep nesting, etc.)
    - Security vulnerabilities (SQL injection, hardcoded secrets, etc.)
    - Maintainability metrics
    """
    
    def __init__(self):
        """Initialize the analyzer."""
        self._security_patterns = self._compile_patterns(SECURITY_PATTERNS)
    
    def _compile_patterns(self, patterns: Dict[str, List[str]]) -> Dict[str, List[re.Pattern]]:
        """Compile regex patterns for efficient matching."""
        compiled = {}
        for category, pattern_list in patterns.items():
            compiled[category] = [re.compile(p, re.IGNORECASE) for p in pattern_list]
        return compiled
    
    def _calculate_complexity(self, source_code: str) -> tuple:
        """Calculate cyclomatic complexity using radon."""
        if not RADON_AVAILABLE:
            return 0, 0.0
        
        try:
            # Cyclomatic complexity
            cc_results = cc_visit(source_code)
            total_cc = sum(block.complexity for block in cc_results) if cc_results else 0
            avg_cc = total_cc / len(cc_results) if cc_results else 0
            
            # Maintainability index
            mi = mi_visit(source_code, multi=False)
            
            return total_cc, mi
        except Exception:
            return 0, 0.0
    
    def _count_nesting_depth(self, source_code: str) -> int:
        """Calculate maximum nesting depth."""
        max_depth = 0
        current_depth = 0
        
        for line in source_code.split('\n'):
            stripped = line.lstrip()
            if not stripped:
                continue
                
            # Count indentation (assuming 4 spaces = 1 level)
            indent = len(line) - len(stripped)
            depth = indent // 4
            
            # Check for control structures
            if any(stripped.startswith(kw) for kw in ['if ', 'for ', 'while ', 'with ', 'try:', 'except', 'elif ', 'else:']):
                current_depth = depth + 1
                max_depth = max(max_depth, current_depth)
        
        return max_depth
    
    def _detect_security_issues(self, source_code: str, file_path: str) -> List[SecurityIssue]:
        """Detect security vulnerabilities in code."""
        issues = []
        lines = source_code.split('\n')
        
        severity_map = {
            "sql_injection": "high",
            "hardcoded_secret": "high",
            "command_injection": "high",
            "path_traversal": "medium",
        }
        
        for line_num, line in enumerate(lines, 1):
            for issue_type, patterns in self._security_patterns.items():
                for pattern in patterns:
                    if pattern.search(line):
                        issues.append(SecurityIssue(
                            issue_type=issue_type,
                            severity=severity_map.get(issue_type, "medium"),
                            line_number=line_num,
                            description=f"Potential {issue_type.replace('_', ' ')} vulnerability",
                            pattern_matched=line.strip()[:100]
                        ))
                        break  # One issue per line per type
        
        return issues
    
    def _detect_code_smells(self, source_code: str, file_path: str) -> List[CodeSmell]:
        """Detect code smells and anti-patterns."""
        smells = []
        lines = source_code.split('\n')
        
        # Check for long methods (rough heuristic)
        in_function = False
        function_start = 0
        function_lines = 0
        
        for line_num, line in enumerate(lines, 1):
            stripped = line.strip()
            
            # Track function boundaries
            if stripped.startswith('def ') or stripped.startswith('async def '):
                if in_function and function_lines > CODE_SMELL_PATTERNS["long_method"]["threshold"]:
                    smells.append(CodeSmell(
                        smell_type="long_method",
                        line_number=function_start,
                        description=f"Method has {function_lines} lines (threshold: 50)",
                        suggestion="Consider breaking this method into smaller, focused methods"
                    ))
                in_function = True
                function_start = line_num
                function_lines = 0
            elif in_function:
                function_lines += 1
            
            # Check for too many parameters
            if 'def ' in line:
                params = re.findall(r'def \w+\(([^)]*)\)', line)
                if params:
                    param_count = len([p for p in params[0].split(',') if p.strip() and p.strip() != 'self'])
                    if param_count > CODE_SMELL_PATTERNS["too_many_params"]["threshold"]:
                        smells.append(CodeSmell(
                            smell_type="too_many_params",
                            line_number=line_num,
                            description=f"Function has {param_count} parameters (threshold: 5)",
                            suggestion="Consider using a configuration object or *args/**kwargs"
                        ))
            
            # Check for TODO/FIXME
            if re.search(CODE_SMELL_PATTERNS["todo_fixme"]["pattern"], line):
                smells.append(CodeSmell(
                    smell_type="todo_fixme",
                    line_number=line_num,
                    description=CODE_SMELL_PATTERNS["todo_fixme"]["description"],
                    suggestion="Address or document this technical debt"
                ))
        
        # Check nesting depth
        max_depth = self._count_nesting_depth(source_code)
        if max_depth > CODE_SMELL_PATTERNS["deep_nesting"]["threshold"]:
            smells.append(CodeSmell(
                smell_type="deep_nesting",
                line_number=1,
                description=f"Maximum nesting depth is {max_depth} (threshold: 4)",
                suggestion="Consider early returns or extracting nested logic"
            ))
        
        return smells
    
    def analyze_code(self, source_code: str, file_path: str = "<string>") -> AnalysisResult:
        """
        Analyze source code for quality and security.
        
        Args:
            source_code: The source code to analyze
            file_path: Optional file path for reporting
            
        Returns:
            AnalysisResult with metrics, issues, and smells
        """
        try:
            lines = source_code.split('\n')
            loc = len([l for l in lines if l.strip() and not l.strip().startswith('#')])
            comment_lines = len([l for l in lines if l.strip().startswith('#')])
            total_lines = len(lines)
            
            # Calculate complexity
            cc, mi = self._calculate_complexity(source_code)
            
            # Detect issues
            security_issues = self._detect_security_issues(source_code, file_path)
            code_smells = self._detect_code_smells(source_code, file_path)
            
            metrics = CodeQualityMetrics(
                cyclomatic_complexity=cc,
                cognitive_complexity=self._count_nesting_depth(source_code),
                lines_of_code=loc,
                comment_ratio=comment_lines / total_lines if total_lines > 0 else 0,
                maintainability_index=mi,
                issues=[
                    {"type": i.issue_type, "severity": i.severity, "line": i.line_number}
                    for i in security_issues
                ]
            )
            
            return AnalysisResult(
                file_path=file_path,
                metrics=metrics,
                security_issues=security_issues,
                code_smells=code_smells,
                success=True
            )
            
        except Exception as e:
            return AnalysisResult(
                file_path=file_path,
                metrics=CodeQualityMetrics(),
                success=False,
                error=str(e)
            )
    
    def analyze_file(self, file_path: str) -> AnalysisResult:
        """Analyze a file from disk."""
        path = Path(file_path)
        
        if not path.exists():
            return AnalysisResult(
                file_path=file_path,
                metrics=CodeQualityMetrics(),
                success=False,
                error="File not found"
            )
        
        try:
            source_code = path.read_text(encoding='utf-8')
            return self.analyze_code(source_code, file_path)
        except Exception as e:
            return AnalysisResult(
                file_path=file_path,
                metrics=CodeQualityMetrics(),
                success=False,
                error=str(e)
            )
    
    def analyze_node(self, node: CodeNode) -> CodeQualityMetrics:
        """Analyze a specific code node."""
        result = self.analyze_code(node.content, node.file_path)
        return result.metrics
    
    def get_complexity_hotspots(
        self, 
        nodes: List[CodeNode], 
        threshold: int = 10
    ) -> List[tuple]:
        """
        Find complexity hotspots in a list of code nodes.
        
        Args:
            nodes: List of code nodes to analyze
            threshold: Minimum complexity to be considered a hotspot
            
        Returns:
            List of (node, complexity) tuples sorted by complexity
        """
        hotspots = []
        
        for node in nodes:
            if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                metrics = self.analyze_node(node)
                if metrics.cyclomatic_complexity >= threshold:
                    hotspots.append((node, metrics.cyclomatic_complexity))
        
        return sorted(hotspots, key=lambda x: x[1], reverse=True)
