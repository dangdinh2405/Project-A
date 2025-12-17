# Context OS

**The Context Operating System** - AI-powered codebase understanding for large-scale code analysis.

## Overview

Context OS is a comprehensive system for understanding massive codebases using AI. It combines:

- 🔍 **Multi-modal Ingestion** - AST parsing, quality metrics, runtime traces
- 🗄️ **Hybrid Knowledge Storage** - Vector (LanceDB) + Graph (KuzuDB) + Summaries
- 🎯 **Intelligent Retrieval** - Two-phase routing, hybrid search, RRF fusion
- 🤖 **Smart Orchestration** - Context compilation, multi-agent coordination

Plus 3 enhanced components:
- 🧬 **Codebase DNA** - Automatic architecture pattern extraction
- 💰 **Context Budget Manager** - Optimal token allocation
- ❓ **Uncertainty Detector** - Confidence scoring and clarification

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      ORCHESTRATION                          │
│  Context Compiler │ Multi-Agent System │ Budget Manager     │
├─────────────────────────────────────────────────────────────┤
│                       RETRIEVAL                             │
│  Query Router │ Hybrid Retriever │ Trace Analyzer           │
├─────────────────────────────────────────────────────────────┤
│                       KNOWLEDGE                             │
│  LanceDB (Vector) │ KuzuDB (Graph) │ Hierarchical Summaries │
├─────────────────────────────────────────────────────────────┤
│                       INGESTION                             │
│  Tree-sitter AST │ Code Analyzer │ Trace Collector          │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Installation

```bash
cd context-os
pip install -r requirements.txt
```

### Configuration

Set your Gemini API key in `.env` or environment:

```bash
export CONTEXT_OS_GEMINI_API_KEY="your-api-key"
```

### Usage

```python
from src.ingestion import ASTParser
from src.knowledge import VectorStore, CodeGraph
from src.retrieval import QueryRouter, HybridRetriever
from src.orchestration import AgentOrchestrator

# 1. Parse codebase
parser = ASTParser()
results = parser.parse_directory("./your-codebase")

# 2. Build knowledge stores
vector_store = VectorStore()
graph_store = CodeGraph()

for result in results:
    vector_store.add_nodes(result.nodes)
    graph_store.add_nodes_batch(result.nodes)
    graph_store.add_edges_batch(result.edges)

# 3. Query
router = QueryRouter()
routing = router.route("What does function X do?")

retriever = HybridRetriever(vector_store, graph_store)
results = retriever.hybrid_search(routing.query, list(routing.extracted_entities.keys()))

# 4. Get answer
orchestrator = AgentOrchestrator(retriever=retriever)
answer = orchestrator.simple_query("What does function X do?", routing.intent)
print(answer)
```

### Run Demo

```bash
python examples/demo.py --codebase ./path/to/codebase --query "What are the main components?"
```

## Project Structure

```
context-os/
├── src/
│   ├── config.py              # Configuration
│   ├── models.py              # Data models
│   ├── ingestion/             # Layer 1
│   │   ├── ast_parser.py      # Tree-sitter parsing
│   │   ├── code_analyzer.py   # Quality metrics
│   │   └── trace_collector.py # Runtime traces
│   ├── knowledge/             # Layer 2
│   │   ├── vector_store.py    # LanceDB
│   │   ├── graph_store.py     # KuzuDB
│   │   └── summarizer.py      # Hierarchical summaries
│   ├── retrieval/             # Layer 3
│   │   ├── router.py          # Query routing
│   │   ├── hybrid_retriever.py# Hybrid search
│   │   └── trace_analyzer.py  # Trace analysis
│   ├── orchestration/         # Layer 4
│   │   ├── context_compiler.py# Context assembly
│   │   └── agents.py          # Multi-agent
│   └── enhanced/              # Enhanced
│       ├── codebase_dna.py    # Architecture extraction
│       ├── budget_manager.py  # Token allocation
│       └── uncertainty.py     # Confidence scoring
├── examples/
│   └── demo.py                # Demo script
├── requirements.txt
└── README.md
```

## Key Features

### 1. Two-Phase Query Routing

```python
router = QueryRouter()
result = router.route("Who calls function X?")
# result.intent = NAVIGATE
# result.primary_strategy = GRAPH_TRAVERSAL
```

### 2. Hybrid Search with RRF

```python
retriever = HybridRetriever(vector_store, graph_store)
results = retriever.hybrid_search("authentication logic", ["login", "auth"])
# Combines vector similarity + graph structure with Reciprocal Rank Fusion
```

### 3. Codebase DNA

```python
extractor = CodebaseDNAExtractor()
dna = extractor.extract(all_nodes)
print(dna.architecture_type)  # "modular-monolith"
print(dna.frameworks)         # ["FastAPI", "React"]
print(dna.design_patterns)    # ["Repository", "Factory"]
```

### 4. Context Budget Management

```python
manager = ContextBudgetManager(total_budget=50000)
allocation = manager.allocate(QueryIntent.DEBUG)
# Allocates: 35% code, 35% traces, 15% examples, ...
```

### 5. Uncertainty Detection

```python
detector = UncertaintyDetector()
analysis = detector.analyze(query, retrieval_result)
if analysis.should_clarify:
    print(analysis.clarification_questions)
```

## Technology Stack

| Component | Technology |
|-----------|------------|
| LLM & Embeddings | Gemini 2.5 Flash |
| Vector DB | LanceDB |
| Graph DB | KuzuDB |
| AST Parser | Tree-sitter |

## License

MIT
