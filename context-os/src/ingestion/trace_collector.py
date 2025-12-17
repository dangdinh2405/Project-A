"""
Runtime trace collector (OpenTelemetry-compatible).

Collects and stores execution traces for runtime analysis.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from contextlib import contextmanager
import threading
import functools

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import TraceSpan


@dataclass
class TraceContext:
    """Context for distributed tracing."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    baggage: Dict[str, str] = field(default_factory=dict)


class SpanBuilder:
    """Builder for creating trace spans."""
    
    def __init__(self, operation_name: str, trace_id: str, parent_span_id: Optional[str] = None):
        self.span_id = f"{int(time.time() * 1000000)}"
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.operation_name = operation_name
        self.start_time = datetime.now()
        self.end_time: Optional[datetime] = None
        self.status = "OK"
        self.attributes: Dict[str, Any] = {}
        self.events: List[Dict] = []
    
    def set_attribute(self, key: str, value: Any) -> "SpanBuilder":
        """Set a span attribute."""
        self.attributes[key] = value
        return self
    
    def add_event(self, name: str, attributes: Optional[Dict] = None) -> "SpanBuilder":
        """Add an event to the span."""
        self.events.append({
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "attributes": attributes or {}
        })
        return self
    
    def set_status(self, status: str, message: str = "") -> "SpanBuilder":
        """Set span status."""
        self.status = status
        if message:
            self.attributes["status_message"] = message
        return self
    
    def finish(self) -> TraceSpan:
        """Finish the span and return TraceSpan."""
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds() * 1000
        
        return TraceSpan(
            span_id=self.span_id,
            parent_id=self.parent_span_id,
            operation_name=self.operation_name,
            start_time=self.start_time,
            end_time=self.end_time,
            duration_ms=duration,
            status=self.status,
            attributes=self.attributes,
            events=self.events
        )


class TraceCollector:
    """
    Collects and manages execution traces.
    
    Provides OpenTelemetry-compatible tracing for:
    - Function execution tracing
    - Performance monitoring
    - Error tracking
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize trace collector.
        
        Args:
            storage_path: Optional path to persist traces
        """
        self.storage_path = Path(storage_path) if storage_path else None
        self._traces: Dict[str, List[TraceSpan]] = {}
        self._active_spans: Dict[str, SpanBuilder] = {}
        self._lock = threading.Lock()
        self._trace_counter = 0
        
        if self.storage_path:
            self.storage_path.mkdir(parents=True, exist_ok=True)
    
    def _generate_trace_id(self) -> str:
        """Generate a unique trace ID."""
        self._trace_counter += 1
        return f"trace_{int(time.time())}_{self._trace_counter}"
    
    def start_trace(self, operation_name: str) -> TraceContext:
        """
        Start a new trace.
        
        Args:
            operation_name: Name of the operation being traced
            
        Returns:
            TraceContext for the new trace
        """
        trace_id = self._generate_trace_id()
        span = SpanBuilder(operation_name, trace_id)
        
        with self._lock:
            self._active_spans[span.span_id] = span
            self._traces[trace_id] = []
        
        return TraceContext(
            trace_id=trace_id,
            span_id=span.span_id
        )
    
    def start_span(
        self, 
        operation_name: str, 
        context: TraceContext
    ) -> TraceContext:
        """
        Start a new span within an existing trace.
        
        Args:
            operation_name: Name of the span operation
            context: Parent trace context
            
        Returns:
            New TraceContext with the span info
        """
        span = SpanBuilder(
            operation_name, 
            context.trace_id, 
            context.span_id
        )
        
        with self._lock:
            self._active_spans[span.span_id] = span
        
        return TraceContext(
            trace_id=context.trace_id,
            span_id=span.span_id,
            parent_span_id=context.span_id
        )
    
    def finish_span(self, context: TraceContext) -> Optional[TraceSpan]:
        """
        Finish a span.
        
        Args:
            context: The trace context containing span to finish
            
        Returns:
            The completed TraceSpan
        """
        with self._lock:
            span_builder = self._active_spans.pop(context.span_id, None)
            if span_builder:
                span = span_builder.finish()
                if context.trace_id in self._traces:
                    self._traces[context.trace_id].append(span)
                return span
        return None
    
    def add_event(self, context: TraceContext, name: str, attributes: Optional[Dict] = None):
        """Add an event to the current span."""
        with self._lock:
            if context.span_id in self._active_spans:
                self._active_spans[context.span_id].add_event(name, attributes)
    
    def set_attribute(self, context: TraceContext, key: str, value: Any):
        """Set an attribute on the current span."""
        with self._lock:
            if context.span_id in self._active_spans:
                self._active_spans[context.span_id].set_attribute(key, value)
    
    def record_exception(self, context: TraceContext, exception: Exception):
        """Record an exception in the current span."""
        with self._lock:
            if context.span_id in self._active_spans:
                span = self._active_spans[context.span_id]
                span.set_status("ERROR", str(exception))
                span.add_event("exception", {
                    "type": type(exception).__name__,
                    "message": str(exception)
                })
    
    @contextmanager
    def trace(self, operation_name: str, parent_context: Optional[TraceContext] = None):
        """
        Context manager for tracing an operation.
        
        Usage:
            with collector.trace("my_operation") as ctx:
                # do work
                collector.set_attribute(ctx, "key", "value")
        """
        if parent_context:
            context = self.start_span(operation_name, parent_context)
        else:
            context = self.start_trace(operation_name)
        
        try:
            yield context
        except Exception as e:
            self.record_exception(context, e)
            raise
        finally:
            self.finish_span(context)
    
    def traced(self, operation_name: Optional[str] = None):
        """
        Decorator for tracing function execution.
        
        Usage:
            @collector.traced("my_function")
            def my_function():
                pass
        """
        def decorator(func):
            op_name = operation_name or func.__name__
            
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                with self.trace(op_name) as ctx:
                    self.set_attribute(ctx, "function", func.__name__)
                    self.set_attribute(ctx, "module", func.__module__)
                    result = func(*args, **kwargs)
                    return result
            
            return wrapper
        return decorator
    
    def get_trace(self, trace_id: str) -> List[TraceSpan]:
        """Get all spans for a trace."""
        with self._lock:
            return self._traces.get(trace_id, []).copy()
    
    def get_all_traces(self) -> Dict[str, List[TraceSpan]]:
        """Get all collected traces."""
        with self._lock:
            return {k: v.copy() for k, v in self._traces.items()}
    
    def clear_traces(self):
        """Clear all collected traces."""
        with self._lock:
            self._traces.clear()
    
    def save_traces(self, file_path: Optional[str] = None):
        """
        Save traces to a JSON file.
        
        Args:
            file_path: Optional path override
        """
        path = Path(file_path) if file_path else self.storage_path / "traces.json"
        
        traces_data = {}
        for trace_id, spans in self._traces.items():
            traces_data[trace_id] = [
                {
                    "span_id": s.span_id,
                    "parent_id": s.parent_id,
                    "operation_name": s.operation_name,
                    "start_time": s.start_time.isoformat(),
                    "end_time": s.end_time.isoformat() if s.end_time else None,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                    "attributes": s.attributes,
                    "events": s.events
                }
                for s in spans
            ]
        
        with open(path, 'w') as f:
            json.dump(traces_data, f, indent=2)
    
    def load_traces(self, file_path: Optional[str] = None):
        """Load traces from a JSON file."""
        path = Path(file_path) if file_path else self.storage_path / "traces.json"
        
        if not path.exists():
            return
        
        with open(path, 'r') as f:
            traces_data = json.load(f)
        
        for trace_id, spans_data in traces_data.items():
            self._traces[trace_id] = [
                TraceSpan(
                    span_id=s["span_id"],
                    parent_id=s["parent_id"],
                    operation_name=s["operation_name"],
                    start_time=datetime.fromisoformat(s["start_time"]),
                    end_time=datetime.fromisoformat(s["end_time"]) if s["end_time"] else None,
                    duration_ms=s["duration_ms"],
                    status=s["status"],
                    attributes=s["attributes"],
                    events=s["events"]
                )
                for s in spans_data
            ]
    
    def get_slow_operations(self, threshold_ms: float = 1000) -> List[TraceSpan]:
        """Find operations that exceeded the duration threshold."""
        slow_spans = []
        for spans in self._traces.values():
            for span in spans:
                if span.duration_ms >= threshold_ms:
                    slow_spans.append(span)
        return sorted(slow_spans, key=lambda s: s.duration_ms, reverse=True)
    
    def get_error_spans(self) -> List[TraceSpan]:
        """Get all spans with error status."""
        error_spans = []
        for spans in self._traces.values():
            for span in spans:
                if span.status == "ERROR":
                    error_spans.append(span)
        return error_spans
    
    def get_trace_tree(self, trace_id: str) -> Dict:
        """
        Build a tree structure of spans for a trace.
        
        Returns nested dict representing the call hierarchy.
        """
        spans = self.get_trace(trace_id)
        if not spans:
            return {}
        
        # Build parent -> children mapping
        children_map: Dict[Optional[str], List[TraceSpan]] = {}
        for span in spans:
            parent = span.parent_id
            if parent not in children_map:
                children_map[parent] = []
            children_map[parent].append(span)
        
        def build_node(span: TraceSpan) -> Dict:
            node = {
                "span_id": span.span_id,
                "operation": span.operation_name,
                "duration_ms": span.duration_ms,
                "status": span.status,
                "children": []
            }
            for child in children_map.get(span.span_id, []):
                node["children"].append(build_node(child))
            return node
        
        # Find root spans (no parent)
        roots = children_map.get(None, [])
        if not roots:
            return {}
        
        return build_node(roots[0])
