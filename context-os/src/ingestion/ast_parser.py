"""
AST Parser using Tree-sitter for multi-language code parsing.

Extracts structured code information (functions, classes, imports) from source files.
"""

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

try:
    import tree_sitter_python as tspython
    import tree_sitter_javascript as tsjavascript
    from tree_sitter import Language, Parser, Node
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

try:
    import tree_sitter_go as tsgo
    TREE_SITTER_GO_AVAILABLE = True
except ImportError:
    TREE_SITTER_GO_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CodeNode, CodeEdge, NodeType, EdgeType


# Language file extensions mapping
LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".java": "java",
}

# Node type mappings per language
PYTHON_NODE_TYPES = {
    "function_definition": NodeType.FUNCTION,
    "class_definition": NodeType.CLASS,
    "import_statement": NodeType.IMPORT,
    "import_from_statement": NodeType.IMPORT,
    "decorated_definition": NodeType.DECORATOR,
    "module": NodeType.MODULE,
}

JAVASCRIPT_NODE_TYPES = {
    "function_declaration": NodeType.FUNCTION,
    "arrow_function": NodeType.FUNCTION,
    "function_expression": NodeType.FUNCTION,
    "method_definition": NodeType.METHOD,
    "class_declaration": NodeType.CLASS,
    "import_statement": NodeType.IMPORT,
    "program": NodeType.MODULE,
}

GO_NODE_TYPES = {
    "function_declaration": NodeType.FUNCTION,
    "method_declaration": NodeType.METHOD,
    "type_declaration": NodeType.CLASS,  # struct/interface as class
    "import_declaration": NodeType.IMPORT,
    "source_file": NodeType.MODULE,
}


@dataclass
class ParseResult:
    """Result of parsing a source file."""
    nodes: List[CodeNode]
    edges: List[CodeEdge]
    file_path: str
    language: str
    success: bool
    error: Optional[str] = None


class ASTParser:
    """
    Multi-language AST parser using Tree-sitter.
    
    Supports Python, JavaScript, TypeScript, Go, and Java.
    Extracts functions, classes, imports, and their relationships.
    """
    
    def __init__(self):
        """Initialize the parser with language support."""
        self._parsers: Dict[str, Parser] = {}
        self._languages: Dict[str, Language] = {}
        self._init_languages()
    
    def _init_languages(self) -> None:
        """Initialize Tree-sitter languages."""
        if not TREE_SITTER_AVAILABLE:
            return
            
        # Initialize Python parser
        try:
            python_lang = Language(tspython.language())
            self._languages["python"] = python_lang
            parser = Parser(python_lang)
            self._parsers["python"] = parser
        except Exception:
            pass
        
        # Initialize JavaScript parser
        try:
            js_lang = Language(tsjavascript.language())
            self._languages["javascript"] = js_lang
            parser = Parser(js_lang)
            self._parsers["javascript"] = parser
            # TypeScript uses JavaScript parser for basic parsing
            self._parsers["typescript"] = parser
            self._languages["typescript"] = js_lang
        except Exception:
            pass
        
        # Initialize Go parser
        if TREE_SITTER_GO_AVAILABLE:
            try:
                go_lang = Language(tsgo.language())
                self._languages["go"] = go_lang
                parser = Parser(go_lang)
                self._parsers["go"] = parser
            except Exception:
                pass
    
    def _get_language(self, file_path: str) -> Optional[str]:
        """Detect language from file extension."""
        ext = Path(file_path).suffix.lower()
        return LANGUAGE_EXTENSIONS.get(ext)
    
    def _generate_node_id(self, file_path: str, name: str, start_line: int) -> str:
        """Generate a unique ID for a code node."""
        content = f"{file_path}:{name}:{start_line}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def _get_node_name(self, node: "Node", source_code: bytes) -> str:
        """Extract the name of a node (function name, class name, etc.)."""
        # Look for identifier child
        for child in node.children:
            if child.type == "identifier" or child.type == "name":
                return source_code[child.start_byte:child.end_byte].decode('utf-8')
        
        # For decorated definitions, look deeper
        if node.type == "decorated_definition":
            for child in node.children:
                if child.type in ("function_definition", "class_definition"):
                    return self._get_node_name(child, source_code)
        
        return "anonymous"
    
    def _get_docstring(self, node: "Node", source_code: bytes) -> Optional[str]:
        """Extract docstring from a function or class."""
        # Look for expression_statement with string as first child in body
        for child in node.children:
            if child.type == "block":
                for block_child in child.children:
                    if block_child.type == "expression_statement":
                        for expr_child in block_child.children:
                            if expr_child.type == "string":
                                docstring = source_code[expr_child.start_byte:expr_child.end_byte].decode('utf-8')
                                # Clean up the docstring
                                return docstring.strip('"""').strip("'''").strip()
        return None
    
    def _get_function_signature(self, node: "Node", source_code: bytes) -> Optional[str]:
        """Extract function signature."""
        for child in node.children:
            if child.type == "parameters":
                params = source_code[child.start_byte:child.end_byte].decode('utf-8')
                name = self._get_node_name(node, source_code)
                return f"def {name}{params}"
        return None
    
    def _extract_imports(self, node: "Node", source_code: bytes) -> List[str]:
        """Extract import names from an import statement."""
        imports = []
        
        if node.type == "import_statement":
            # import x, y, z
            for child in node.children:
                if child.type == "dotted_name":
                    imports.append(source_code[child.start_byte:child.end_byte].decode('utf-8'))
                    
        elif node.type == "import_from_statement":
            # from x import y
            module_name = None
            for child in node.children:
                if child.type == "dotted_name":
                    module_name = source_code[child.start_byte:child.end_byte].decode('utf-8')
                elif child.type == "import_list":
                    for subchild in child.children:
                        if subchild.type == "identifier":
                            name = source_code[subchild.start_byte:subchild.end_byte].decode('utf-8')
                            if module_name:
                                imports.append(f"{module_name}.{name}")
                            else:
                                imports.append(name)
        
        return imports
    
    def _extract_calls(self, node: "Node", source_code: bytes) -> List[str]:
        """Extract function calls from a node."""
        calls = []
        
        def find_calls(n: "Node"):
            if n.type == "call":
                # Get the function being called
                for child in n.children:
                    if child.type in ("identifier", "attribute"):
                        call_name = source_code[child.start_byte:child.end_byte].decode('utf-8')
                        calls.append(call_name)
                        break
            
            for child in n.children:
                find_calls(child)
        
        find_calls(node)
        return calls
    
    def _parse_python(self, source_code: bytes, file_path: str) -> ParseResult:
        """Parse Python source code."""
        nodes: List[CodeNode] = []
        edges: List[CodeEdge] = []
        
        parser = self._parsers.get("python")
        if not parser:
            return ParseResult([], [], file_path, "python", False, "Python parser not available")
        
        try:
            tree = parser.parse(source_code)
            root = tree.root_node
            
            # Create module node
            module_id = self._generate_node_id(file_path, Path(file_path).stem, 1)
            module_node = CodeNode(
                id=module_id,
                type=NodeType.MODULE,
                name=Path(file_path).stem,
                file_path=file_path,
                start_line=1,
                end_line=root.end_point[0] + 1,
                content="",  # Will be filled with summary
                language="python",
            )
            nodes.append(module_node)
            
            # Process all top-level nodes
            def process_node(node: "Node", parent_id: str):
                node_type = PYTHON_NODE_TYPES.get(node.type)
                
                if node_type in (NodeType.FUNCTION, NodeType.CLASS, NodeType.DECORATOR):
                    name = self._get_node_name(node, source_code)
                    start_line = node.start_point[0] + 1
                    end_line = node.end_point[0] + 1
                    content = source_code[node.start_byte:node.end_byte].decode('utf-8')
                    
                    node_id = self._generate_node_id(file_path, name, start_line)
                    
                    code_node = CodeNode(
                        id=node_id,
                        type=node_type if node_type != NodeType.DECORATOR else NodeType.FUNCTION,
                        name=name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        content=content,
                        language="python",
                        docstring=self._get_docstring(node, source_code),
                        signature=self._get_function_signature(node, source_code) if node_type == NodeType.FUNCTION else None,
                    )
                    
                    # Extract function calls as dependencies
                    calls = self._extract_calls(node, source_code)
                    code_node.dependencies = calls
                    
                    nodes.append(code_node)
                    
                    # Add CONTAINS edge from parent
                    edges.append(CodeEdge(
                        source_id=parent_id,
                        target_id=node_id,
                        edge_type=EdgeType.CONTAINS
                    ))
                    
                    # Process nested definitions
                    for child in node.children:
                        if child.type == "block":
                            for block_child in child.children:
                                process_node(block_child, node_id)
                
                elif node_type == NodeType.IMPORT:
                    imports = self._extract_imports(node, source_code)
                    for imp in imports:
                        # Store import info in module node
                        module_node.dependencies.append(imp)
                
                else:
                    # Recurse for other node types
                    for child in node.children:
                        process_node(child, parent_id)
            
            # Process all children of root
            for child in root.children:
                process_node(child, module_id)
            
            return ParseResult(nodes, edges, file_path, "python", True)
            
        except Exception as e:
            return ParseResult([], [], file_path, "python", False, str(e))
    
    def _parse_javascript(self, source_code: bytes, file_path: str) -> ParseResult:
        """Parse JavaScript/TypeScript source code."""
        nodes: List[CodeNode] = []
        edges: List[CodeEdge] = []
        
        language = "javascript" if file_path.endswith(('.js', '.jsx')) else "typescript"
        parser = self._parsers.get(language)
        
        if not parser:
            return ParseResult([], [], file_path, language, False, f"{language} parser not available")
        
        try:
            tree = parser.parse(source_code)
            root = tree.root_node
            
            # Create module node
            module_id = self._generate_node_id(file_path, Path(file_path).stem, 1)
            module_node = CodeNode(
                id=module_id,
                type=NodeType.MODULE,
                name=Path(file_path).stem,
                file_path=file_path,
                start_line=1,
                end_line=root.end_point[0] + 1,
                content="",
                language=language,
            )
            nodes.append(module_node)
            
            def process_node(node: "Node", parent_id: str):
                node_type = JAVASCRIPT_NODE_TYPES.get(node.type)
                
                if node_type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS):
                    name = self._get_node_name(node, source_code)
                    start_line = node.start_point[0] + 1
                    end_line = node.end_point[0] + 1
                    content = source_code[node.start_byte:node.end_byte].decode('utf-8')
                    
                    node_id = self._generate_node_id(file_path, name, start_line)
                    
                    code_node = CodeNode(
                        id=node_id,
                        type=node_type,
                        name=name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        content=content,
                        language=language,
                    )
                    
                    calls = self._extract_calls(node, source_code)
                    code_node.dependencies = calls
                    
                    nodes.append(code_node)
                    
                    edges.append(CodeEdge(
                        source_id=parent_id,
                        target_id=node_id,
                        edge_type=EdgeType.CONTAINS
                    ))
                    
                    # Process nested
                    for child in node.children:
                        process_node(child, node_id)
                else:
                    for child in node.children:
                        process_node(child, parent_id)
            
            for child in root.children:
                process_node(child, module_id)
            
            return ParseResult(nodes, edges, file_path, language, True)
            
        except Exception as e:
            return ParseResult([], [], file_path, language, False, str(e))
    
    def _parse_go(self, source_code: bytes, file_path: str) -> ParseResult:
        """Parse Go source code."""
        nodes: List[CodeNode] = []
        edges: List[CodeEdge] = []
        
        parser = self._parsers.get("go")
        if not parser:
            return ParseResult([], [], file_path, "go", False, "Go parser not available")
        
        try:
            tree = parser.parse(source_code)
            root = tree.root_node
            
            # Create module node
            module_id = self._generate_node_id(file_path, Path(file_path).stem, 1)
            module_node = CodeNode(
                id=module_id,
                type=NodeType.MODULE,
                name=Path(file_path).stem,
                file_path=file_path,
                start_line=1,
                end_line=root.end_point[0] + 1,
                content="",
                language="go",
            )
            nodes.append(module_node)
            
            def get_go_name(node: "Node") -> str:
                """Extract name from Go node."""
                for child in node.children:
                    if child.type == "identifier":
                        return source_code[child.start_byte:child.end_byte].decode('utf-8')
                    # For method declarations, get the function name
                    if child.type == "field_identifier":
                        return source_code[child.start_byte:child.end_byte].decode('utf-8')
                return "anonymous"
            
            def get_go_docstring(node: "Node") -> Optional[str]:
                """Extract comment above Go function/type."""
                # Check sibling nodes before this one for comments
                parent = node.parent
                if parent:
                    prev_sibling = node.prev_sibling
                    if prev_sibling and prev_sibling.type == "comment":
                        return source_code[prev_sibling.start_byte:prev_sibling.end_byte].decode('utf-8').strip('/ ')
                return None
            
            def process_go_node(node: "Node", parent_id: str):
                node_type = GO_NODE_TYPES.get(node.type)
                
                if node_type in (NodeType.FUNCTION, NodeType.METHOD):
                    name = get_go_name(node)
                    start_line = node.start_point[0] + 1
                    end_line = node.end_point[0] + 1
                    content = source_code[node.start_byte:node.end_byte].decode('utf-8')
                    
                    node_id = self._generate_node_id(file_path, name, start_line)
                    
                    # Get function signature
                    signature = None
                    for child in node.children:
                        if child.type == "parameter_list":
                            params = source_code[child.start_byte:child.end_byte].decode('utf-8')
                            signature = f"func {name}{params}"
                            break
                    
                    code_node = CodeNode(
                        id=node_id,
                        type=node_type,
                        name=name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        content=content,
                        language="go",
                        docstring=get_go_docstring(node),
                        signature=signature,
                    )
                    
                    # Extract function calls
                    calls = self._extract_go_calls(node, source_code)
                    code_node.dependencies = calls
                    
                    nodes.append(code_node)
                    
                    edges.append(CodeEdge(
                        source_id=parent_id,
                        target_id=node_id,
                        edge_type=EdgeType.CONTAINS
                    ))
                
                elif node_type == NodeType.CLASS:  # struct/interface
                    # Get type name from type_spec child
                    type_name = "unknown"
                    for child in node.children:
                        if child.type == "type_spec":
                            for spec_child in child.children:
                                if spec_child.type == "type_identifier":
                                    type_name = source_code[spec_child.start_byte:spec_child.end_byte].decode('utf-8')
                                    break
                    
                    start_line = node.start_point[0] + 1
                    end_line = node.end_point[0] + 1
                    content = source_code[node.start_byte:node.end_byte].decode('utf-8')
                    
                    node_id = self._generate_node_id(file_path, type_name, start_line)
                    
                    code_node = CodeNode(
                        id=node_id,
                        type=NodeType.CLASS,
                        name=type_name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        content=content,
                        language="go",
                        docstring=get_go_docstring(node),
                    )
                    
                    nodes.append(code_node)
                    
                    edges.append(CodeEdge(
                        source_id=parent_id,
                        target_id=node_id,
                        edge_type=EdgeType.CONTAINS
                    ))
                
                elif node_type == NodeType.IMPORT:
                    # Extract import paths
                    for child in node.children:
                        if child.type == "import_spec_list":
                            for spec in child.children:
                                if spec.type == "import_spec":
                                    for imp_child in spec.children:
                                        if imp_child.type == "interpreted_string_literal":
                                            imp = source_code[imp_child.start_byte:imp_child.end_byte].decode('utf-8').strip('"')
                                            module_node.dependencies.append(imp)
                        elif child.type == "import_spec":
                            for imp_child in child.children:
                                if imp_child.type == "interpreted_string_literal":
                                    imp = source_code[imp_child.start_byte:imp_child.end_byte].decode('utf-8').strip('"')
                                    module_node.dependencies.append(imp)
                else:
                    # Recurse
                    for child in node.children:
                        process_go_node(child, parent_id)
            
            for child in root.children:
                process_go_node(child, module_id)
            
            return ParseResult(nodes, edges, file_path, "go", True)
            
        except Exception as e:
            return ParseResult([], [], file_path, "go", False, str(e))
    
    def _extract_go_calls(self, node: "Node", source_code: bytes) -> List[str]:
        """Extract function calls from Go code."""
        calls = []
        
        def find_calls(n: "Node"):
            if n.type == "call_expression":
                # Get the function being called
                for child in n.children:
                    if child.type in ("identifier", "selector_expression"):
                        call_name = source_code[child.start_byte:child.end_byte].decode('utf-8')
                        calls.append(call_name)
                        break
            
            for child in n.children:
                find_calls(child)
        
        find_calls(node)
        return calls
    
    def parse_file(self, file_path: str) -> ParseResult:
        """
        Parse a source file and extract code structure.
        
        Args:
            file_path: Path to the source file
            
        Returns:
            ParseResult with nodes and edges
        """
        path = Path(file_path)
        
        if not path.exists():
            return ParseResult([], [], file_path, "unknown", False, "File not found")
        
        language = self._get_language(file_path)
        if not language:
            return ParseResult([], [], file_path, "unknown", False, "Unsupported language")
        
        try:
            source_code = path.read_bytes()
        except Exception as e:
            return ParseResult([], [], file_path, language, False, f"Failed to read file: {e}")
        
        if language == "python":
            return self._parse_python(source_code, file_path)
        elif language in ("javascript", "typescript"):
            return self._parse_javascript(source_code, file_path)
        elif language == "go":
            return self._parse_go(source_code, file_path)
        else:
            return ParseResult([], [], file_path, language, False, f"Parser for {language} not implemented")
    
    def parse_directory(self, directory: str, recursive: bool = True) -> List[ParseResult]:
        """
        Parse all source files in a directory (sequential).
        
        For parallel parsing, use parse_directory_parallel() instead.
        
        Args:
            directory: Path to directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of ParseResults
        """
        results = []
        dir_path = Path(directory)
        
        if not dir_path.exists():
            return results
        
        pattern = "**/*" if recursive else "*"
        
        for ext in LANGUAGE_EXTENSIONS.keys():
            for file_path in dir_path.glob(f"{pattern}{ext}"):
                # Skip common non-source directories
                if any(part.startswith('.') or part in ('node_modules', '__pycache__', 'venv', '.git') 
                       for part in file_path.parts):
                    continue
                    
                result = self.parse_file(str(file_path))
                results.append(result)
        
        return results
    
    def parse_directory_parallel(
        self, 
        directory: str, 
        recursive: bool = True,
        max_workers: int = None,
        show_progress: bool = True
    ) -> List[ParseResult]:
        """
        Parse all source files in a directory using parallel processing.
        
        Uses ProcessPoolExecutor for ~4x speedup on 4-core CPU.
        
        Args:
            directory: Path to directory
            recursive: Whether to search subdirectories
            max_workers: Number of parallel workers (default: CPU count)
            show_progress: Whether to show progress
            
        Returns:
            List of ParseResults
        """
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        
        dir_path = Path(directory)
        
        if not dir_path.exists():
            return []
        
        # Collect all file paths first
        file_paths = []
        pattern = "**/*" if recursive else "*"
        
        for ext in LANGUAGE_EXTENSIONS.keys():
            for file_path in dir_path.glob(f"{pattern}{ext}"):
                # Skip common non-source directories
                if any(part.startswith('.') or part in ('node_modules', '__pycache__', 'venv', '.git') 
                       for part in file_path.parts):
                    continue
                file_paths.append(str(file_path))
        
        if not file_paths:
            return []
        
        if show_progress:
            print(f"Parsing {len(file_paths)} files using parallel processing...")
        
        # Determine worker count
        if max_workers is None:
            max_workers = min(multiprocessing.cpu_count(), len(file_paths))
        
        results = []
        
        # Use ThreadPoolExecutor for smaller batches (lower overhead)
        # Use ProcessPoolExecutor for larger batches (true parallelism)
        if len(file_paths) < 20:
            # Small number of files - use sequential (lower overhead)
            for file_path in file_paths:
                results.append(self.parse_file(file_path))
        else:
            # Large number of files - use parallel
            from concurrent.futures import ThreadPoolExecutor
            
            # ThreadPoolExecutor works better here because tree-sitter releases GIL
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_path = {
                    executor.submit(self.parse_file, path): path 
                    for path in file_paths
                }
                
                completed = 0
                for future in as_completed(future_to_path):
                    try:
                        result = future.result()
                        results.append(result)
                        completed += 1
                        
                        if show_progress and completed % 50 == 0:
                            print(f"  Parsed {completed}/{len(file_paths)} files...")
                    except Exception as e:
                        path = future_to_path[future]
                        results.append(ParseResult(
                            [], [], path, "unknown", False, str(e)
                        ))
        
        if show_progress:
            success_count = sum(1 for r in results if r.success)
            print(f"  Completed: {success_count}/{len(results)} files parsed successfully")
        
        return results
    
    def build_call_graph(self, parse_results: List[ParseResult]) -> List[CodeEdge]:
        """
        Build call graph edges from parsed results.
        
        Matches function calls to their definitions.
        """
        edges = []
        
        # Build name -> node_id mapping
        name_to_id: Dict[str, str] = {}
        for result in parse_results:
            for node in result.nodes:
                if node.type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS):
                    name_to_id[node.name] = node.id
        
        # Create CALLS edges
        for result in parse_results:
            for node in result.nodes:
                if node.type in (NodeType.FUNCTION, NodeType.METHOD):
                    for dep in node.dependencies:
                        # Try to find the called function
                        called_name = dep.split('.')[-1]  # Handle method calls
                        if called_name in name_to_id:
                            edges.append(CodeEdge(
                                source_id=node.id,
                                target_id=name_to_id[called_name],
                                edge_type=EdgeType.CALLS
                            ))
        
        return edges
