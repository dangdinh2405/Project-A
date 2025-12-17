"""
Codebase DNA - Automatic architecture pattern extraction.

Extracts high-level architectural fingerprint from a codebase.
"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime
import re

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import (
    CodeNode, NodeType, CodebaseDNA, ArchitectureLayer, 
    DomainEntity, APIEndpoint, Hotspot
)
from config import get_settings

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# Common architecture layer patterns
LAYER_PATTERNS = {
    "presentation": ["controller", "handler", "view", "route", "api", "endpoint", "rest"],
    "business": ["service", "usecase", "logic", "domain", "core", "manager"],
    "data": ["repository", "dao", "store", "database", "db", "model", "entity"],
    "infrastructure": ["config", "util", "helper", "middleware", "adapter", "client"],
}

# Framework detection patterns
FRAMEWORK_PATTERNS = {
    "FastAPI": ["from fastapi", "@app.get", "@app.post", "FastAPI()"],
    "Flask": ["from flask", "@app.route", "Flask(__name__)"],
    "Django": ["django.db", "django.http", "django.views"],
    "Express": ["express()", "app.get", "app.post", "require('express')"],
    "React": ["import React", "useState", "useEffect", "jsx"],
    "Vue": ["Vue.component", "createApp", ".vue"],
    "Spring": ["@RestController", "@Service", "@Repository", "@Autowired"],
    "Go Gin": ["gin.Default", "c.JSON", "gin.Context"],
    "Go Fiber": ["fiber.New", "c.JSON", "fiber.Ctx"],
}

# Design pattern detection
DESIGN_PATTERNS = {
    "Repository": ["Repository", "repo", "findById", "findAll", "save", "delete"],
    "Factory": ["Factory", "create", "newInstance", "build"],
    "Singleton": ["getInstance", "_instance", "singleton"],
    "Observer": ["subscribe", "notify", "observer", "listener", "emit"],
    "Strategy": ["Strategy", "execute", "algorithm"],
    "Decorator": ["@decorator", "wrapper", "decorate"],
    "Adapter": ["Adapter", "adapt", "convert"],
}


class CodebaseDNAExtractor:
    """
    Extracts architectural DNA from a codebase.
    
    Analyzes:
    - Architecture type (monolith, microservices, etc.)
    - Layer structure (presentation, business, data)
    - Domain entities and relationships
    - API surface
    - Technology stack
    - Design patterns
    - Complexity hotspots
    """
    
    ARCHITECTURE_PROMPT = """Analyze the following codebase structure and determine:
1. Architecture type (monolith, modular-monolith, microservices, layered)
2. Main components and their responsibilities
3. Overall design quality

File structure:
{file_structure}

Module summaries:
{module_summaries}

Provide a concise analysis:"""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the extractor."""
        if GENAI_AVAILABLE:
            settings = get_settings()
            genai.configure(api_key=api_key or settings.gemini_api_key)
            self.model = genai.GenerativeModel(settings.llm_model)
        else:
            self.model = None
    
    def _detect_languages(self, nodes: List[CodeNode]) -> Dict[str, float]:
        """Detect language distribution in the codebase."""
        lang_lines: Dict[str, int] = defaultdict(int)
        
        for node in nodes:
            if node.type == NodeType.MODULE:
                lines = node.end_line - node.start_line
                lang_lines[node.language] += lines
        
        total = sum(lang_lines.values()) or 1
        return {lang: count / total for lang, count in lang_lines.items()}
    
    def _detect_frameworks(self, nodes: List[CodeNode]) -> List[str]:
        """Detect frameworks used in the codebase."""
        detected = set()
        
        all_content = "\n".join(node.content[:1000] for node in nodes[:100])
        
        for framework, patterns in FRAMEWORK_PATTERNS.items():
            for pattern in patterns:
                if pattern in all_content:
                    detected.add(framework)
                    break
        
        return list(detected)
    
    def _detect_design_patterns(self, nodes: List[CodeNode]) -> List[str]:
        """Detect design patterns in the codebase."""
        detected = set()
        
        for node in nodes:
            node_text = f"{node.name} {node.content[:500]}"
            for pattern_name, indicators in DESIGN_PATTERNS.items():
                for indicator in indicators:
                    if indicator.lower() in node_text.lower():
                        detected.add(pattern_name)
                        break
        
        return list(detected)
    
    def _classify_layers(self, nodes: List[CodeNode]) -> List[ArchitectureLayer]:
        """Classify code into architectural layers."""
        layer_nodes: Dict[str, List[str]] = defaultdict(list)
        
        for node in nodes:
            path_lower = node.file_path.lower()
            name_lower = node.name.lower()
            
            for layer_name, patterns in LAYER_PATTERNS.items():
                if any(p in path_lower or p in name_lower for p in patterns):
                    layer_nodes[layer_name].append(node.file_path)
                    break
        
        layers = []
        for layer_name, files in layer_nodes.items():
            unique_files = list(set(files))
            layers.append(ArchitectureLayer(
                name=layer_name.capitalize(),
                description=f"{layer_name.capitalize()} layer with {len(unique_files)} files",
                packages=unique_files[:10],
                dependencies=[]
            ))
        
        return layers
    
    def _extract_entities(self, nodes: List[CodeNode]) -> List[DomainEntity]:
        """Extract domain entities from class definitions."""
        entities = []
        
        class_nodes = [n for n in nodes if n.type == NodeType.CLASS]
        
        for node in class_nodes[:20]:  # Limit for performance
            # Extract attributes (simple heuristic)
            attrs = re.findall(r'self\.(\w+)\s*=', node.content)
            
            # Extract methods
            methods = re.findall(r'def\s+(\w+)\s*\(', node.content)
            methods = [m for m in methods if not m.startswith('_') or m == '__init__']
            
            entities.append(DomainEntity(
                name=node.name,
                description=node.docstring or f"Class {node.name}",
                source_file=node.file_path,
                attributes=list(set(attrs))[:10],
                methods=methods[:10]
            ))
        
        return entities
    
    def _extract_apis(self, nodes: List[CodeNode]) -> Tuple[List[APIEndpoint], List[APIEndpoint]]:
        """Extract API endpoints from route definitions."""
        public_apis = []
        internal_apis = []
        
        # Look for route decorators
        route_pattern = r'@(?:app|router|api)\.(get|post|put|delete|patch)\s*\(["\']([^"\']+)["\']'
        
        for node in nodes:
            if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                matches = re.findall(route_pattern, node.content, re.IGNORECASE)
                
                for method, path in matches:
                    endpoint = APIEndpoint(
                        path=path,
                        method=method.upper(),
                        handler_function=node.name,
                        file_path=node.file_path,
                        description=node.docstring or ""
                    )
                    
                    # Classify as public or internal
                    if any(x in path for x in ['/internal', '/admin', '/_']):
                        internal_apis.append(endpoint)
                    else:
                        public_apis.append(endpoint)
        
        return public_apis, internal_apis
    
    def _find_hotspots(
        self, 
        nodes: List[CodeNode], 
        complexity_analyzer: Optional[any] = None
    ) -> List[Hotspot]:
        """Find complexity hotspots in the codebase."""
        hotspots = []
        
        for node in nodes:
            if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                # Simple heuristic: count lines and nesting
                lines = node.end_line - node.start_line
                nesting = node.content.count('    ') // lines if lines > 0 else 0
                
                # Calculate a simple complexity score
                score = lines * 0.1 + nesting * 2
                
                if score > 5 or lines > 50:
                    reason = []
                    if lines > 50:
                        reason.append(f"Long method ({lines} lines)")
                    if nesting > 3:
                        reason.append(f"Deep nesting (level {nesting})")
                    
                    hotspots.append(Hotspot(
                        file_path=node.file_path,
                        function_name=node.name,
                        complexity_score=score,
                        lines_of_code=lines,
                        reason=", ".join(reason) if reason else "High complexity"
                    ))
        
        # Sort by complexity and return top hotspots
        hotspots.sort(key=lambda x: x.complexity_score, reverse=True)
        return hotspots[:10]
    
    def _detect_cross_cutting(self, nodes: List[CodeNode]) -> List[str]:
        """Detect cross-cutting concerns."""
        concerns = set()
        
        keywords = {
            "logging": ["logger", "logging", "log."],
            "caching": ["cache", "redis", "memcache"],
            "authentication": ["auth", "login", "jwt", "token"],
            "authorization": ["permission", "role", "access", "authorize"],
            "validation": ["validate", "validator", "schema"],
            "error_handling": ["try:", "except", "catch", "error"],
            "metrics": ["metric", "prometheus", "statsd"],
        }
        
        all_content = "\n".join(node.content[:200] for node in nodes[:50]).lower()
        
        for concern, patterns in keywords.items():
            if any(p in all_content for p in patterns):
                concerns.add(concern)
        
        return list(concerns)
    
    def _detect_architecture_type(
        self, 
        layers: List[ArchitectureLayer],
        file_count: int,
        module_count: int
    ) -> str:
        """Determine the architecture type."""
        # Simple heuristics
        if module_count > 10 and len(layers) >= 3:
            return "modular-monolith"
        elif module_count > 20:
            return "microservices"
        elif len(layers) >= 2:
            return "layered"
        else:
            return "monolith"
    
    def _generate_summary(
        self, 
        dna: CodebaseDNA, 
        file_structure: str,
        module_summaries: str
    ) -> str:
        """Generate high-level summary using LLM."""
        if not self.model:
            return f"A {dna.architecture_type} codebase with {len(dna.layers)} layers and {len(dna.core_entities)} domain entities."
        
        try:
            prompt = self.ARCHITECTURE_PROMPT.format(
                file_structure=file_structure[:2000],
                module_summaries=module_summaries[:2000]
            )
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=300,
                    temperature=0.3
                )
            )
            
            return response.text.strip()
        except Exception:
            return f"A {dna.architecture_type} codebase with {len(dna.layers)} layers."
    
    def extract(
        self, 
        nodes: List[CodeNode],
        file_structure: Optional[str] = None,
        module_summaries: Optional[str] = None
    ) -> CodebaseDNA:
        """
        Extract complete codebase DNA.
        
        Args:
            nodes: All parsed code nodes
            file_structure: Optional formatted file tree
            module_summaries: Optional module summaries
            
        Returns:
            CodebaseDNA with all extracted information
        """
        # Extract all components
        languages = self._detect_languages(nodes)
        frameworks = self._detect_frameworks(nodes)
        patterns = self._detect_design_patterns(nodes)
        layers = self._classify_layers(nodes)
        entities = self._extract_entities(nodes)
        public_apis, internal_apis = self._extract_apis(nodes)
        hotspots = self._find_hotspots(nodes)
        cross_cutting = self._detect_cross_cutting(nodes)
        
        # Determine architecture type
        module_nodes = [n for n in nodes if n.type == NodeType.MODULE]
        arch_type = self._detect_architecture_type(layers, len(nodes), len(module_nodes))
        
        # Build DNA
        dna = CodebaseDNA(
            architecture_type=arch_type,
            layers=layers,
            core_entities=entities,
            public_apis=public_apis,
            internal_apis=internal_apis,
            languages=languages,
            frameworks=frameworks,
            databases=[],  # Would need specific detection
            design_patterns=patterns,
            cross_cutting_concerns=cross_cutting,
            complexity_hotspots=hotspots,
            test_coverage=0.0,  # Would need test file analysis
            dependency_health=0.8,  # Placeholder
            generated_at=datetime.now()
        )
        
        # Generate summary
        dna.summary = self._generate_summary(
            dna,
            file_structure or "",
            module_summaries or ""
        )
        
        return dna
    
    def to_context_string(self, dna: CodebaseDNA, max_length: int = 2000) -> str:
        """
        Convert DNA to a context string for LLM prompts.
        
        Args:
            dna: CodebaseDNA to convert
            max_length: Maximum string length
            
        Returns:
            Formatted context string
        """
        parts = [
            f"# Codebase DNA",
            f"\n## Architecture: {dna.architecture_type}",
            f"\n{dna.summary}",
            f"\n## Languages: {', '.join(f'{k} ({v*100:.0f}%)' for k, v in dna.languages.items())}",
            f"\n## Frameworks: {', '.join(dna.frameworks) or 'None detected'}",
            f"\n## Design Patterns: {', '.join(dna.design_patterns) or 'None detected'}",
        ]
        
        if dna.layers:
            parts.append("\n## Layers:")
            for layer in dna.layers[:4]:
                parts.append(f"- {layer.name}: {layer.description}")
        
        if dna.core_entities:
            parts.append(f"\n## Core Entities: {', '.join(e.name for e in dna.core_entities[:5])}")
        
        if dna.public_apis:
            parts.append(f"\n## API Endpoints: {len(dna.public_apis)} public, {len(dna.internal_apis)} internal")
        
        result = "\n".join(parts)
        
        if len(result) > max_length:
            result = result[:max_length-3] + "..."
        
        return result
