"""
Trace analyzer for runtime behavior analysis.

Analyzes execution traces for debugging and performance optimization.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import TraceSpan


@dataclass
class PerformanceIssue:
    """Detected performance issue."""
    operation: str
    issue_type: str  # slow, bottleneck, n+1, etc.
    severity: str  # critical, warning, info
    duration_ms: float
    description: str
    suggestion: str


@dataclass
class ErrorAnalysis:
    """Analysis of an error trace."""
    operation: str
    error_type: str
    message: str
    root_cause: Optional[str]
    stack_trace: List[str]
    related_operations: List[str]


@dataclass
class TraceAnalysisResult:
    """Complete trace analysis result."""
    trace_id: str
    total_duration_ms: float
    span_count: int
    performance_issues: List[PerformanceIssue]
    errors: List[ErrorAnalysis]
    hot_paths: List[str]
    summary: str


class TraceAnalyzer:
    """
    Analyzes execution traces for insights.
    
    Detects:
    - Performance bottlenecks
    - N+1 query patterns
    - Error root causes
    - Hot paths
    """
    
    # Thresholds
    SLOW_OPERATION_MS = 1000
    BOTTLENECK_RATIO = 0.5  # If operation takes >50% of parent
    N_PLUS_1_THRESHOLD = 5  # Same operation called 5+ times
    
    def __init__(self, trace_collector: Optional[Any] = None):
        """
        Initialize the analyzer.
        
        Args:
            trace_collector: TraceCollector instance
        """
        self.trace_collector = trace_collector
    
    def _build_span_tree(self, spans: List[TraceSpan]) -> Dict[str, List[TraceSpan]]:
        """Build parent -> children mapping."""
        tree: Dict[str, List[TraceSpan]] = defaultdict(list)
        for span in spans:
            parent = span.parent_id or "root"
            tree[parent].append(span)
        return tree
    
    def _detect_slow_operations(self, spans: List[TraceSpan]) -> List[PerformanceIssue]:
        """Detect slow operations."""
        issues = []
        
        for span in spans:
            if span.duration_ms >= self.SLOW_OPERATION_MS:
                issues.append(PerformanceIssue(
                    operation=span.operation_name,
                    issue_type="slow_operation",
                    severity="warning" if span.duration_ms < 5000 else "critical",
                    duration_ms=span.duration_ms,
                    description=f"Operation {span.operation_name} took {span.duration_ms:.2f}ms",
                    suggestion="Consider optimizing or caching this operation"
                ))
        
        return issues
    
    def _detect_bottlenecks(self, spans: List[TraceSpan]) -> List[PerformanceIssue]:
        """Detect operations that dominate their parent's time."""
        issues = []
        tree = self._build_span_tree(spans)
        span_map = {s.span_id: s for s in spans}
        
        for span in spans:
            if span.parent_id and span.parent_id in span_map:
                parent = span_map[span.parent_id]
                if parent.duration_ms > 0:
                    ratio = span.duration_ms / parent.duration_ms
                    if ratio >= self.BOTTLENECK_RATIO:
                        issues.append(PerformanceIssue(
                            operation=span.operation_name,
                            issue_type="bottleneck",
                            severity="warning",
                            duration_ms=span.duration_ms,
                            description=f"Operation takes {ratio*100:.1f}% of parent's time",
                            suggestion=f"Optimize {span.operation_name} to improve {parent.operation_name}"
                        ))
        
        return issues
    
    def _detect_n_plus_1(self, spans: List[TraceSpan]) -> List[PerformanceIssue]:
        """Detect N+1 query patterns."""
        issues = []
        
        # Count operations by name within each parent
        parent_operations: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        for span in spans:
            parent = span.parent_id or "root"
            parent_operations[parent][span.operation_name] += 1
        
        for parent, operations in parent_operations.items():
            for op_name, count in operations.items():
                if count >= self.N_PLUS_1_THRESHOLD:
                    # Check if it looks like a query
                    if any(kw in op_name.lower() for kw in ['query', 'fetch', 'get', 'select', 'find']):
                        issues.append(PerformanceIssue(
                            operation=op_name,
                            issue_type="n_plus_1",
                            severity="critical",
                            duration_ms=0,  # Aggregate
                            description=f"Operation {op_name} called {count} times in same context",
                            suggestion="Consider batching these operations or using eager loading"
                        ))
        
        return issues
    
    def _analyze_errors(self, spans: List[TraceSpan]) -> List[ErrorAnalysis]:
        """Analyze error traces."""
        errors = []
        span_map = {s.span_id: s for s in spans}
        
        for span in spans:
            if span.status == "ERROR":
                # Find related operations (siblings and parent)
                related = []
                if span.parent_id:
                    # Add siblings
                    for s in spans:
                        if s.parent_id == span.parent_id and s.span_id != span.span_id:
                            related.append(s.operation_name)
                    # Add parent
                    if span.parent_id in span_map:
                        related.insert(0, span_map[span.parent_id].operation_name)
                
                # Extract error info from events
                error_type = "Unknown"
                message = span.attributes.get("status_message", "")
                stack_trace = []
                
                for event in span.events:
                    if event.get("name") == "exception":
                        attrs = event.get("attributes", {})
                        error_type = attrs.get("type", error_type)
                        message = attrs.get("message", message)
                
                errors.append(ErrorAnalysis(
                    operation=span.operation_name,
                    error_type=error_type,
                    message=message,
                    root_cause=self._infer_root_cause(span, span_map),
                    stack_trace=stack_trace,
                    related_operations=related[:5]
                ))
        
        return errors
    
    def _infer_root_cause(self, error_span: TraceSpan, span_map: Dict[str, TraceSpan]) -> Optional[str]:
        """Try to infer the root cause of an error."""
        # Simple heuristic: look for common error patterns
        message = error_span.attributes.get("status_message", "").lower()
        
        if "timeout" in message:
            return "Network or database timeout"
        elif "connection" in message:
            return "Connection failure - check network/database availability"
        elif "permission" in message or "unauthorized" in message:
            return "Permission or authentication issue"
        elif "not found" in message:
            return "Resource not found - check if data exists"
        elif "null" in message or "none" in message:
            return "Null/None value where not expected"
        
        return None
    
    def _find_hot_paths(self, spans: List[TraceSpan], top_n: int = 3) -> List[str]:
        """Find the most time-consuming execution paths."""
        # Aggregate time by operation
        operation_times: Dict[str, float] = defaultdict(float)
        
        for span in spans:
            operation_times[span.operation_name] += span.duration_ms
        
        # Sort by total time
        sorted_ops = sorted(operation_times.items(), key=lambda x: x[1], reverse=True)
        
        return [op for op, _ in sorted_ops[:top_n]]
    
    def analyze_trace(self, trace_id: str) -> TraceAnalysisResult:
        """
        Perform complete analysis of a trace.
        
        Args:
            trace_id: ID of the trace to analyze
            
        Returns:
            TraceAnalysisResult with all findings
        """
        if not self.trace_collector:
            return TraceAnalysisResult(
                trace_id=trace_id,
                total_duration_ms=0,
                span_count=0,
                performance_issues=[],
                errors=[],
                hot_paths=[],
                summary="No trace collector available"
            )
        
        spans = self.trace_collector.get_trace(trace_id)
        
        if not spans:
            return TraceAnalysisResult(
                trace_id=trace_id,
                total_duration_ms=0,
                span_count=0,
                performance_issues=[],
                errors=[],
                hot_paths=[],
                summary="Trace not found"
            )
        
        # Calculate total duration from root span
        root_spans = [s for s in spans if s.parent_id is None]
        total_duration = sum(s.duration_ms for s in root_spans)
        
        # Detect issues
        slow_issues = self._detect_slow_operations(spans)
        bottleneck_issues = self._detect_bottlenecks(spans)
        n_plus_1_issues = self._detect_n_plus_1(spans)
        
        all_issues = slow_issues + bottleneck_issues + n_plus_1_issues
        
        # Analyze errors
        errors = self._analyze_errors(spans)
        
        # Find hot paths
        hot_paths = self._find_hot_paths(spans)
        
        # Generate summary
        summary_parts = [f"Trace completed in {total_duration:.2f}ms with {len(spans)} spans."]
        
        if errors:
            summary_parts.append(f"Found {len(errors)} error(s).")
        if all_issues:
            critical = sum(1 for i in all_issues if i.severity == "critical")
            if critical:
                summary_parts.append(f"{critical} critical performance issue(s) detected.")
        if hot_paths:
            summary_parts.append(f"Hot path: {hot_paths[0]}")
        
        return TraceAnalysisResult(
            trace_id=trace_id,
            total_duration_ms=total_duration,
            span_count=len(spans),
            performance_issues=all_issues,
            errors=errors,
            hot_paths=hot_paths,
            summary=" ".join(summary_parts)
        )
    
    def compare_traces(
        self, 
        trace_id_1: str, 
        trace_id_2: str
    ) -> Dict[str, Any]:
        """
        Compare two traces for performance regression.
        
        Returns:
            Comparison summary
        """
        result1 = self.analyze_trace(trace_id_1)
        result2 = self.analyze_trace(trace_id_2)
        
        return {
            "trace_1": {
                "id": trace_id_1,
                "duration_ms": result1.total_duration_ms,
                "span_count": result1.span_count,
                "issues": len(result1.performance_issues),
                "errors": len(result1.errors)
            },
            "trace_2": {
                "id": trace_id_2,
                "duration_ms": result2.total_duration_ms,
                "span_count": result2.span_count,
                "issues": len(result2.performance_issues),
                "errors": len(result2.errors)
            },
            "duration_change_pct": (
                (result2.total_duration_ms - result1.total_duration_ms) 
                / result1.total_duration_ms * 100
                if result1.total_duration_ms > 0 else 0
            ),
            "regression": result2.total_duration_ms > result1.total_duration_ms * 1.1
        }
    
    def get_operation_stats(self, trace_ids: Optional[List[str]] = None) -> Dict[str, Dict]:
        """
        Get aggregate statistics for operations across traces.
        
        Returns:
            Dict of operation -> stats
        """
        if not self.trace_collector:
            return {}
        
        traces = self.trace_collector.get_all_traces()
        
        if trace_ids:
            traces = {k: v for k, v in traces.items() if k in trace_ids}
        
        stats: Dict[str, Dict] = {}
        
        for trace_id, spans in traces.items():
            for span in spans:
                op = span.operation_name
                if op not in stats:
                    stats[op] = {
                        "count": 0,
                        "total_ms": 0,
                        "min_ms": float('inf'),
                        "max_ms": 0,
                        "errors": 0
                    }
                
                stats[op]["count"] += 1
                stats[op]["total_ms"] += span.duration_ms
                stats[op]["min_ms"] = min(stats[op]["min_ms"], span.duration_ms)
                stats[op]["max_ms"] = max(stats[op]["max_ms"], span.duration_ms)
                if span.status == "ERROR":
                    stats[op]["errors"] += 1
        
        # Calculate averages
        for op in stats:
            if stats[op]["count"] > 0:
                stats[op]["avg_ms"] = stats[op]["total_ms"] / stats[op]["count"]
            if stats[op]["min_ms"] == float('inf'):
                stats[op]["min_ms"] = 0
        
        return stats
