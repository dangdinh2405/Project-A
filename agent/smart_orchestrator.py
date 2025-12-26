"""
Smart Orchestrator - LLM-powered intelligent pipeline.

Requires both code context and DB context before running agents.
Uses OrchestratorBrain for intelligent routing decisions.
"""

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, List
from pathlib import Path
import subprocess
import sys
import os
import getpass

# Add paths
AGENT_PATH = Path(__file__).parent
CONTEXT_OS_PATH = AGENT_PATH.parent / "context-os" / "src"
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(CONTEXT_OS_PATH))

from shared import SharedContext
from facade import ContextOSFacade
from brain import OrchestratorBrain, RequestAnalysis, AgentFlowDecision
from agents import PMAgent, NavigatorAgent, ArchitectAgent, EngineerAgent, QAAgent


@dataclass
class PipelineResult:
    """Result from SmartOrchestrator pipeline."""
    success: bool
    stages_completed: List[str]
    pm_result: Optional[Any] = None
    navigation_result: Optional[Any] = None
    plan: Optional[Any] = None
    changes: Optional[Any] = None
    qa_result: Optional[Any] = None
    error: Optional[str] = None
    analysis: Optional[RequestAnalysis] = None
    agent_flow: Optional[AgentFlowDecision] = None
    
    def summary(self) -> str:
        """Get pipeline summary."""
        parts = [
            f"Pipeline: {'✅ SUCCESS' if self.success else '❌ FAILED'}",
            f"Stages: {' → '.join(self.stages_completed)}"
        ]
        if self.analysis:
            parts.append(f"Type: {self.analysis.request_type}, Complexity: {self.analysis.complexity}")
        if self.error:
            parts.append(f"Error: {self.error}")
        return "\n".join(parts)


class SmartOrchestrator:
    """
    Orchestrator with LLM brain for intelligent routing.
    
    REQUIRES both code context AND DB context before agents run.
    """
    
    def __init__(
        self,
        codebase_path: str,
        db_credentials: Optional["DatabaseCredentials"] = None,
        llm=None
    ):
        """
        Initialize Smart Orchestrator.
        
        Args:
            codebase_path: Path to the codebase
            db_credentials: Optional DB credentials (will load from .env if not provided)
            llm: LLM instance for brain and summarization
        """
        self.codebase_path = Path(codebase_path)
        self.db_credentials = db_credentials
        self.llm = llm
        
        # 🧠 LLM Brain - init FIRST (doesn't need context)
        self.brain = OrchestratorBrain(llm)
        
        # Contexts - init BEFORE agents
        self.code_context = None
        self.db_context = None
        
        # Agents - init AFTER both contexts ready
        self.agents: Dict = {}
        self.shared: Optional[SharedContext] = None
        self.facade: Optional[ContextOSFacade] = None
    
    def run(self, request: str) -> PipelineResult:
        """
        Run pipeline with intelligent routing.
        
        Args:
            request: User's request
            
        Returns:
            PipelineResult with all outputs
        """
        stages_completed = []
        
        try:
            # ═══════════════════════════════════════════════════════════════
            # PHASE 1: ENSURE ALL CONTEXTS (BEFORE AGENTS)
            # ═══════════════════════════════════════════════════════════════
            
            # Step 1: REQUIRE Code Context
            print("\n📂 Phase 1: Ensuring contexts...")
            self._ensure_code_context()
            stages_completed.append("code_context")
            
            # Step 2: REQUIRE DB Context  
            self._ensure_db_context()
            stages_completed.append("db_context")
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 2: INIT AGENTS (only after contexts ready)
            # ═══════════════════════════════════════════════════════════════
            
            print("\n🤖 Phase 2: Initializing agents...")
            self._init_agents()
            stages_completed.append("agents_init")
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 3: LLM BRAIN ANALYSIS & ROUTING
            # ═══════════════════════════════════════════════════════════════
            
            print("\n🧠 Phase 3: Brain analysis...")
            
            # Get context summaries for brain
            code_summary = self.code_context if isinstance(self.code_context, str) else ""
            db_summary = self.db_context.to_context_string(max_tables=10) if self.db_context else ""
            
            # Brain analyzes request
            analysis = self.brain.analyze_request(request, code_summary, db_summary)
            print(f"   Type: {analysis.request_type}, Complexity: {analysis.complexity}")
            
            # Brain decides agent flow
            agent_flow = self.brain.decide_agent_flow(request, analysis)
            print(f"   Agents: {' → '.join(agent_flow.agents)}")
            
            stages_completed.append("brain_analysis")
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 4: EXECUTE AGENTS
            # ═══════════════════════════════════════════════════════════════
            
            print("\n⚙️ Phase 4: Executing agents...")
            
            result = PipelineResult(
                success=True,
                stages_completed=stages_completed,
                analysis=analysis,
                agent_flow=agent_flow
            )
            
            for agent_name in agent_flow.agents:
                print(f"\n   Running {agent_name}...")
                agent_result = self._run_agent(agent_name, request)
                
                # Store result
                if agent_name == "pm":
                    result.pm_result = agent_result
                elif agent_name == "navigator":
                    result.navigation_result = agent_result
                elif agent_name == "architect":
                    result.plan = agent_result
                elif agent_name == "engineer":
                    result.changes = agent_result
                elif agent_name == "qa":
                    result.qa_result = agent_result
                
                stages_completed.append(agent_name)
                
                # Check if should continue
                retry_decision = self.brain.should_retry_agent(agent_name, agent_result, None)
                if retry_decision.action == "abort":
                    result.success = False
                    result.error = retry_decision.reasoning
                    break
            
            result.stages_completed = stages_completed
            return result
            
        except Exception as e:
            return PipelineResult(
                success=False,
                stages_completed=stages_completed,
                error=str(e)
            )
    
    def _ensure_code_context(self):
        """REQUIRE code context - run prepare_context.py if missing."""
        if self.code_context is not None:
            return
        
        # Check if already indexed (prepare_context creates 'vectors' folder)
        db_path = self.codebase_path / ".context-os"
        if not (db_path / "vectors").exists():
            print("   📂 Code context not found. Running prepare_context.py...")
            self._run_prepare_context()
        else:
            print("   📂 Found existing code context")
        
        # Load facade
        self.facade = ContextOSFacade(str(self.codebase_path), str(db_path))
        self.code_context = self.facade.get_project_summary()
        stats = self.facade.get_stats()
        print(f"   ✅ Code context loaded: {stats.get('total_nodes', 0)} nodes, {stats.get('modules', 0)} modules")
    
    def _run_prepare_context(self):
        """Run prepare_context.py script."""
        script_path = AGENT_PATH / "scripts" / "prepare_context.py"
        
        cmd = [sys.executable, str(script_path), str(self.codebase_path)]
        print(f"   Running: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            cwd=str(AGENT_PATH.parent)
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"prepare_context.py failed: {result.stderr}")
    
    def _ensure_db_context(self):
        """REQUIRE DB context - ask for credentials if missing."""
        print("\n   🗄️ Loading database context...")
        
        if self.db_context is not None:
            print("   ✅ DB context already loaded")
            return
        
        # Try to load from cache first
        if self.facade and self.facade.is_db_context_cached():
            self.db_context = self.facade.load_cached_db_context()
            if self.db_context:
                print(f"   ✅ DB context loaded from cache: {len(self.db_context.tables)} tables")
                return
        
        # Load credentials from .env if not provided
        if self.db_credentials is None:
            print("   🔍 Looking for DB credentials in .env...")
            self.db_credentials = self._load_credentials_from_env()
        
        # If still no credentials, ask user interactively
        MAX_RETRIES = 3
        for attempt in range(MAX_RETRIES):
            if self.db_credentials is None:
                print("   ⚠️ No DB credentials found. Please provide:")
                self.db_credentials = self._ask_for_credentials()
            
            try:
                self.db_context = self.facade.get_database_context(
                    self.db_credentials,
                    llm=self.llm
                )
                print(f"   ✅ DB context loaded: {len(self.db_context.tables)} tables")
                return
                
            except Exception as e:
                error_msg = str(e).lower()
                if "authentication" in error_msg or "password" in error_msg:
                    print(f"   ❌ Wrong password (attempt {attempt + 1}/{MAX_RETRIES})")
                elif "timeout" in error_msg or "connect" in error_msg:
                    print(f"   ❌ Connection failed (attempt {attempt + 1}/{MAX_RETRIES})")
                else:
                    print(f"   ❌ Error: {e}")
                self.db_credentials = None
        
        raise RuntimeError(
            "Failed to connect to database after 3 attempts.\n"
            "Cannot proceed without DB context."
        )
    
    def _load_credentials_from_env(self) -> Optional["DatabaseCredentials"]:
        """
        Load DB credentials from .env file using LLM for intelligent parsing.
        
        LLM analyzes the .env content to detect credentials regardless of naming convention.
        """
        from database import DatabaseCredentials, DatabaseType
        
        # Try project .env first
        env_path = self.codebase_path / ".env"
        if not env_path.exists():
            env_path = Path.cwd() / ".env"
        
        if not env_path.exists():
            print("   ⚠️ No .env file found")
            return None
        
        # Read env content
        with open(env_path, 'r', encoding='utf-8') as f:
            env_content = f.read()
        
        # If we have LLM, use it for smart parsing
        if self.llm:
            print("   🧠 Using LLM to analyze .env...")
            creds = self._analyze_env_with_llm(env_content)
            if creds:
                print(f"   📄 LLM detected credentials: {creds.connection_string()}")
                return creds
        
        # Fallback to rule-based parsing
        env_vars = {}
        for line in env_content.split('\n'):
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                env_vars[key.strip()] = value.strip().strip('"').strip("'")
        
        creds = DatabaseCredentials.from_env(env_vars)
        if creds:
            print(f"   📄 Loaded credentials from .env: {creds.connection_string()}")
        return creds
    
    def _analyze_env_with_llm(self, env_content: str) -> Optional["DatabaseCredentials"]:
        """Use LLM to intelligently parse .env and extract DB credentials."""
        from database import DatabaseCredentials, DatabaseType
        import json
        
        prompt = f'''You are analyzing a .env file to extract database connection credentials.

Given these environment variables:
{env_content}

Find the database connection information and return JSON only:
{{
    "db_type": "postgresql|mysql|mongodb|redis",
    "host": "the hostname or IP",
    "port": "the port number",
    "database": "the database name",
    "user": "the username",
    "password": "the password"
}}

Rules:
1. Look for any variables that suggest database connection (HOST, SERVER, PORT, USER, PASSWORD, DB, DATABASE, URI, URL)
2. The prefix might be: POSTGRES_, MYSQL_, MONGO_, REDIS_, DB_, DATABASE_, or any custom prefix
3. If you see a connection URL like postgresql://user:pass@host:port/db, parse it
4. If you can't find a field, use null
5. Default ports: PostgreSQL=5432, MySQL=3306, MongoDB=27017, Redis=6379

Return ONLY the JSON, no explanation.'''

        try:
            # Call LLM
            if hasattr(self.llm, 'generate'):
                response = self.llm.generate(prompt, max_tokens=300)
            elif hasattr(self.llm, 'generate_content'):
                # Gemini API
                response = self.llm.generate_content(prompt).text
            else:
                return None
            
            # Parse JSON from response
            json_str = response.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            
            # Map db_type string to enum
            db_type_str = data.get("db_type", "postgresql").lower()
            type_map = {
                "postgresql": DatabaseType.POSTGRESQL,
                "postgres": DatabaseType.POSTGRESQL,
                "mysql": DatabaseType.MYSQL,
                "mongodb": DatabaseType.MONGODB,
                "mongo": DatabaseType.MONGODB,
                "redis": DatabaseType.REDIS,
            }
            db_type = type_map.get(db_type_str, DatabaseType.POSTGRESQL)
            
            # Default ports
            default_ports = {
                DatabaseType.POSTGRESQL: 5432,
                DatabaseType.MYSQL: 3306,
                DatabaseType.MONGODB: 27017,
                DatabaseType.REDIS: 6379,
            }
            
            host = data.get("host")
            if not host:
                return None
            
            port = data.get("port")
            if port:
                port = int(port)
            else:
                port = default_ports.get(db_type, 5432)
            
            return DatabaseCredentials(
                host=host,
                port=port,
                database=data.get("database") or "",
                user=data.get("user") or "",
                password=data.get("password") or "",
                db_type=db_type
            )
            
        except Exception as e:
            print(f"   ⚠️ LLM parsing failed: {e}, using rule-based")
            return None
    
    def _ask_for_credentials(self) -> "DatabaseCredentials":
        """Interactive credential input."""
        from database import DatabaseCredentials, DatabaseType
        
        print("\n🔐 Database connection required:")
        
        db_type_str = input("  Database type (postgresql/mysql/mongodb/redis): ").strip() or "postgresql"
        try:
            db_type = DatabaseType(db_type_str.lower())
        except ValueError:
            db_type = DatabaseType.POSTGRESQL
        
        host = input("  Host: ").strip() or "localhost"
        
        default_port = {
            DatabaseType.POSTGRESQL: "5432",
            DatabaseType.MYSQL: "3306",
            DatabaseType.MONGODB: "27017",
            DatabaseType.REDIS: "6379"
        }.get(db_type, "5432")
        
        port = int(input(f"  Port [{default_port}]: ").strip() or default_port)
        database = input("  Database: ").strip()
        user = input("  User (read-only): ").strip()
        password = getpass.getpass("  Password: ")
        
        creds = DatabaseCredentials(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            db_type=db_type
        )
        
        # Offer to save to .env
        save = input("\n  Save to .env? (y/n): ").strip().lower()
        if save == 'y':
            self._save_credentials_to_env(creds)
        
        return creds
    
    def _save_credentials_to_env(self, creds: "DatabaseCredentials"):
        """Save credentials to .env file."""
        env_path = self.codebase_path / ".env"
        
        # Read existing content
        existing = ""
        if env_path.exists():
            with open(env_path, 'r') as f:
                existing = f.read()
        
        # Remove old DB_ lines
        lines = [l for l in existing.split('\n') if not l.startswith('DB_')]
        
        # Add new credentials
        lines.append("\n# Database credentials")
        lines.append(creds.to_env_string())
        
        with open(env_path, 'w') as f:
            f.write('\n'.join(lines))
        
        print(f"   ✅ Saved to {env_path}")
    
    def _init_agents(self):
        """Init shared context only (agents are lazy loaded)."""
        if self.shared:
            return
        
        self.shared = SharedContext()
        self.shared.set("code_context", self.code_context)
        self.shared.set("db_context", self.db_context)
        self.agents = {}
        print("   ✅ Shared context initialized")
    
    def _get_agent(self, agent_name: str):
        """Lazy load agent - only init when actually needed."""
        if agent_name in self.agents:
            return self.agents[agent_name]
        
        # Ensure shared context exists
        if not self.shared:
            self._init_agents()
        
        # Lazy create agent
        agent_name = agent_name.lower()
        
        if agent_name == "pm":
            self.agents["pm"] = PMAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm
            )
        elif agent_name == "navigator":
            self.agents["navigator"] = NavigatorAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm
            )
        elif agent_name == "architect":
            self.agents["architect"] = ArchitectAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm
            )
        elif agent_name == "engineer":
            self.agents["engineer"] = EngineerAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm
            )
        elif agent_name == "qa":
            self.agents["qa"] = QAAgent(
                facade=self.facade,
                shared=self.shared,
                llm=self.llm
            )
        else:
            raise ValueError(f"Unknown agent: {agent_name}")
        
        return self.agents[agent_name]
    
    def _run_agent(self, agent_name: str, request: str) -> Any:
        """Internal: Run a specific agent."""
        agent = self.agents.get(agent_name)
        if not agent:
            raise ValueError(f"Unknown agent: {agent_name}")
        
        return agent.run(request)
    
    def run_agent(self, agent_name: str, query: str = None) -> Any:
        """
        Public method to run a specific agent.
        
        Compatible with session.py.
        Auto-initializes contexts if not ready.
        
        Args:
            agent_name: pm, navigator, architect, engineer, qa
            query: Query/request for the agent
            
        Returns:
            Agent result
        """
        # Ensure contexts are ready
        if not self.code_context:
            self._ensure_code_context()
        
        # DB context is optional for individual agent runs
        if not self.db_context:
            try:
                self._ensure_db_context()
            except Exception as e:
                print(f"   ⚠️ DB context unavailable: {e}")
                # Continue without DB context
        
        # Ensure agents are initialized
        if not self.agents:
            self._init_agents()
        
        # Store user request
        if query:
            self._user_request = query
        
        # Get agent (lazy loaded)
        agent = self._get_agent(agent_name)
        
        return agent.run(query or getattr(self, '_user_request', ''))
    
    def refresh_db_context(self):
        """Force refresh DB context (ignore cache)."""
        print("🔄 Refreshing DB context...")
        if self.db_credentials and self.facade:
            self.db_context = self.facade.get_database_context(
                self.db_credentials,
                force_refresh=True,
                llm=self.llm
            )
            # Update shared context
            if self.shared:
                self.shared.set("db_context", self.db_context)
            print(f"✅ Refreshed: {len(self.db_context.tables)} tables")
