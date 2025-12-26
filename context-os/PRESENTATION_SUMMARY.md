# Context-OS: Technical System Overview

## 1. System-Level Architecture

**Context-OS** is an intelligent, agentic system designed to understand, analyze, and interact with large codebases. It employs a **Retrieval-Augmented Generation (RAG)** architecture enhanced by a **Hybrid Graph-Vector Memory** and a **Multi-Agent Orchestrator**.

The system operates in three main phases:
*   **Ingestion**: Parsing source code into structured data (AST) and semantic embeddings.
*   **Storage**: Indexing data into a Knowledge Graph (KuzuDB) for structural relationships and a Vector Database (LanceDB) for semantic search.
*   **Orchestration**: A multi-agent system that plans, searches, analyzes, and executes tasks using the compiled context.

---

## 2. Main Modules & Responsibilities

*   **Ingestion Engine (`src/ingestion`)**
    *   **Responsibility**: Parsing raw source code into structured Abstract Syntax Trees (AST).
    *   **Key Component**: `ASTParser` (wraps Tree-sitter).
    *   **Output**: Nodes (Functions, Classes) and Edges (Calls, Imports).

*   **Knowledge Store (`src/database`, `src/knowledge`)**
    *   **Responsibility**: Persisting structural and semantic data.
    *   **Components**:
        *   `GraphStore`: Manages the Code Property Graph (KuzuDB).
        *   `VectorStore`: Manages semantic embeddings (LanceDB).
        *   `Connector`: Abstract interface for SQL/NoSQL metadata storage.

*   **Context Compiler (`src/context`)**
    *   **Responsibility**: Assembling the "optimal" context for the LLM within a token budget.
    *   **Key Component**: `SmartContextCompiler`.
    *   **Logic**: Dynamically selects project summaries, file contents, code snippets, and graph relationships based on query relevance.

*   **Orchestrator (`src/orchestration`)**
    *   **Responsibility**: Coordinating the agent workflow.
    *   **Key Component**: `Orchestrator` and `BaseAgent`.
    *   **Agents**:
        *   **Planner**: Decomposes complex user requests.
        *   **Searcher**: Executes hybrid search strategies.
        *   **Analyzer**: Synthesizes findings.
        *   **Coder/Reviewer**: Generates and verifies code.

*   **Meta-RAG (`src/meta_rag`)**
    *   **Responsibility**: Advanced retrieval strategies involving query decomposition and reflection to improve answer quality.

---

## 3. Core Technologies

| Category | Technology | Usage |
| :--- | :--- | :--- |
| **Language** | **Python** | Core runtime environment. |
| **Parsing** | **Tree-sitter** | Robust, multi-language AST parsing (Python, JS, Go, Java). |
| **Graph DB** | **KuzuDB** | Storing code relationships (Call Graphs, Dependencies). |
| **Vector DB** | **LanceDB** | Storing semantic embeddings of code chunks. |
| **LLM / AI** | **Gemini / OpenAI** | Intelligence for agents and embedding generation. |
| **Connectors** | **PostgreSQL / Redis** | Metadata and caching layers. |

---

## 4. High-Level Data Flow

1.  **Code Ingestion**:
    *   `Source Code` -> `ASTParser` -> `CodeNodes` & `CodeEdges`.
    *   `CodeNodes` -> `Embedding Model` -> `Vectors`.

2.  **Context Loading**:
    *   `Nodes/Edges` -> `KuzuDB` (Graph).
    *   `Vectors` -> `LanceDB` (Vector).

3.  **Query Execution (Agent Loop)**:
    *   **User Query** -> `Orchestrator` -> `Planner Agent`.
    *   `Planner` -> `Searcher` -> **Hybrid Search** (Graph Traversal + Vector Similarity).
    *   **Results** -> `Context Compiler` -> `Optimized Prompt` (Budget-constrained).
    *   `Prompt` -> `Analyzer/Coder Agent` -> **Final Response/Action**.

---

## 5. Key Design Choices & Trade-offs

*   **Hybrid Storage (Graph + Vector)**
    *   *Choice*: Combining KuzuDB (Graph) with LanceDB (Vector).
    *   *Rationale*: Vector search is good for "vague" semantic concepts, while Graph search is essential for precise structural questions (e.g., "What calls this function?").
    *   *Trade-off*: Higher complexity in ingestion and synchronization compared to a simple vector-only RAG.

*   **Tree-sitter for Parsing**
    *   *Choice*: Using an AST parser instead of Regex or simple text splitting.
    *   *Rationale*: Provides 100% accurate identification of code blocks (classes, functions) regardless of formatting.
    *   *Trade-off*: Slower ingestion process than text splitting; requires language-specific grammars.

*   **Smart Context Compilation**
    *   *Choice*: Dynamic context assembly with a strict `ContextBudget`.
    *   *Rationale*: LLMs have fixed context windows (and costs). Simply stuffing all retrieved files often leads to "lost in the middle" phenomena.
    *   *Trade-off*: Computationally more expensive to select and trim context before sending to LLM.

*   **Agentic Architecture**
    *   *Choice*: Specialized agents (Planner, Searcher, Coder) instead of a single zero-shot prompt.
    *   *Rationale*: Allows self-correction (Reflection) and handling of complex multi-step tasks.
    *   *Trade-off*: Higher latency due to multiple LLM round-trips.
