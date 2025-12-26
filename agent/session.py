"""
Session Manager for Interactive SDLC Pipeline.

Manages hybrid interactive + auto-save sessions:
- Load/save session state
- Conversation history tracking
- Auto-save after each exchange
- Resume from clarification

Usage:
    python session.py --codebase "E:\my-project"
    
    # Or with existing session
    python session.py --session session_abc123.json
"""

import json
import uuid
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from pathlib import Path
import sys

# Add paths
AGENT_PATH = Path(__file__).parent
CONTEXT_OS_PATH = AGENT_PATH.parent / "context-os" / "src"
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(CONTEXT_OS_PATH))


@dataclass
class Message:
    """A message in the conversation."""
    role: str  # user, agent, system
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent_name: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        return cls(**data)


@dataclass
class SessionState:
    """State of an interactive session."""
    session_id: str
    codebase_path: str
    created_at: str
    updated_at: str
    current_stage: str  # pm, navigator, architect, engineer, qa, done
    needs_clarification: bool = False
    history: List[Message] = field(default_factory=list)
    pm_result: Optional[Dict] = None
    navigation_result: Optional[Dict] = None
    plan: Optional[Dict] = None
    
    def to_dict(self) -> dict:
        data = asdict(self)
        data["history"] = [m.to_dict() if isinstance(m, Message) else m for m in self.history]
        return data
    
    @classmethod
    def from_dict(cls, data: dict) -> "SessionState":
        data["history"] = [Message.from_dict(m) if isinstance(m, dict) else m for m in data.get("history", [])]
        return cls(**data)


class SessionManager:
    """
    Manages interactive sessions with auto-save.
    
    Features:
    - Auto-save after each exchange
    - Resume from previous session
    - Conversation history
    - Stage tracking
    
    Example:
        session = SessionManager("e:/my-project")
        session.start_interactive()
    """
    
    SESSIONS_DIR = AGENT_PATH / ".sessions"
    
    def __init__(
        self,
        codebase_path: str,
        session_file: Optional[str] = None,
        verbose: bool = True
    ):
        self.codebase_path = Path(codebase_path)
        self.verbose = verbose
        self.state: Optional[SessionState] = None
        
        # Ensure sessions directory exists
        self.SESSIONS_DIR.mkdir(exist_ok=True)
        
        # Initialize LLM for orchestrator brain
        self.llm = self._init_llm()
        
        # Initialize SmartOrchestrator (with LLM brain)
        from smart_orchestrator import SmartOrchestrator
        self.orchestrator = SmartOrchestrator(
            codebase_path=str(codebase_path),
            llm=self.llm
        )
        
        # Load or create session
        if session_file:
            self.load(session_file)
        else:
            self._prompt_session_choice()
    
    def _init_llm(self):
        """Initialize LLM for orchestrator brain using context-os config."""
        try:
            # Use get_default_llm which tries Foundry -> Ollama -> Gemini
            from llm import get_default_llm
            llm = get_default_llm()
            self.log(f"✅ LLM: {llm.provider_name}/{llm.model_name}")
            return llm
        except Exception as e:
            self.log(f"⚠️ LLM init failed: {e}")
            return None
    
    def _prompt_session_choice(self):
        """Ask user to continue old session or create new."""
        existing = self._list_recent_sessions()
        
        if existing:
            print("\n" + "="*60)
            print("📂 EXISTING SESSIONS")
            print("="*60)
            for i, (path, state) in enumerate(existing[:5], 1):
                print(f"  {i}. {state.session_id[:8]}... | Stage: {state.current_stage} | {state.updated_at[:10]}")
            print(f"  0. Create new session")
            print("="*60)
            
            choice = input("\n🔹 Enter choice (0-5): ").strip()
            
            if choice == "0" or not choice:
                self._create_new_session()
            elif choice.isdigit() and 1 <= int(choice) <= len(existing):
                self.load(str(existing[int(choice)-1][0]))
            else:
                self._create_new_session()
        else:
            self._create_new_session()
    
    def _list_recent_sessions(self) -> List[tuple]:
        """List recent sessions for this codebase."""
        sessions = []
        for f in self.SESSIONS_DIR.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding='utf-8'))
                state = SessionState.from_dict(data)
                if Path(state.codebase_path) == self.codebase_path:
                    sessions.append((f, state))
            except:
                pass
        
        # Sort by updated_at
        sessions.sort(key=lambda x: x[1].updated_at, reverse=True)
        return sessions
    
    def _create_new_session(self):
        """Create a new session."""
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        now = datetime.now().isoformat()
        
        self.state = SessionState(
            session_id=session_id,
            codebase_path=str(self.codebase_path),
            created_at=now,
            updated_at=now,
            current_stage="pm",
            history=[]
        )
        
        # Add system message
        self.state.history.append(Message(
            role="system",
            content=f"Session started for codebase: {self.codebase_path}"
        ))
        
        self._save()
        self.log(f"✅ New session created: {session_id}")
    
    def load(self, path: str):
        """Load session from file."""
        file_path = Path(path)
        if not file_path.exists():
            file_path = self.SESSIONS_DIR / path
        
        if not file_path.exists():
            raise FileNotFoundError(f"Session not found: {path}")
        
        data = json.loads(file_path.read_text(encoding='utf-8'))
        self.state = SessionState.from_dict(data)
        
        # Restore orchestrator state
        if self.state.pm_result:
            from agents.pm.agent import PMResult
            pm_result = PMResult(**self.state.pm_result)
            self.orchestrator.shared.set("pm_result", pm_result)
        
        self.log(f"✅ Loaded session: {self.state.session_id}")
        self.log(f"   Stage: {self.state.current_stage}")
        self.log(f"   History: {len(self.state.history)} messages")
    
    def _save(self):
        """Auto-save session to file."""
        if not self.state:
            return
        
        self.state.updated_at = datetime.now().isoformat()
        
        file_path = self.SESSIONS_DIR / f"{self.state.session_id}.json"
        
        # Serialize PM result if exists (check shared is initialized)
        if self.orchestrator.shared and self.orchestrator.shared.has("pm_result"):
            pm_result = self.orchestrator.shared.get("pm_result")
            self.state.pm_result = asdict(pm_result)
        
        file_path.write_text(json.dumps(self.state.to_dict(), indent=2, ensure_ascii=False), encoding='utf-8')
    
    def log(self, msg: str):
        """Print if verbose."""
        if self.verbose:
            print(msg)
    
    def add_message(self, role: str, content: str, agent_name: str = ""):
        """Add message and auto-save."""
        self.state.history.append(Message(
            role=role,
            content=content,
            agent_name=agent_name
        ))
        self._save()
    
    def start_interactive(self):
        """Start interactive conversation loop."""
        print("\n" + "="*60)
        print("🚀 INTERACTIVE SDLC SESSION")
        print("="*60)
        print("Type your request. Commands: /quit, /status, /history")
        print("="*60)
        
        # Show last messages if resuming
        if len(self.state.history) > 1:
            print("\n📜 Previous conversation:")
            for msg in self.state.history[-5:]:
                if msg.role == "user":
                    print(f"  You: {msg.content[:80]}...")
                elif msg.role == "agent":
                    print(f"  {msg.agent_name}: {msg.content[:80]}...")
            
            if self.state.needs_clarification:
                print("\n⚠️ Waiting for your clarification...")
        
        # Main loop
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith("/"):
                    self._handle_command(user_input)
                    continue
                
                # Process input
                self._process_input(user_input)
                
            except KeyboardInterrupt:
                print("\n\n👋 Session saved. Goodbye!")
                break
            except EOFError:
                break
    
    def _handle_command(self, cmd: str):
        """Handle slash commands."""
        if cmd == "/quit":
            print("👋 Session saved. Goodbye!")
            raise KeyboardInterrupt
        elif cmd == "/status":
            print(f"\n📊 Status:")
            print(f"   Session: {self.state.session_id}")
            print(f"   Stage: {self.state.current_stage}")
            print(f"   Messages: {len(self.state.history)}")
            print(f"   Needs clarification: {self.state.needs_clarification}")
        elif cmd == "/history":
            print(f"\n📜 History ({len(self.state.history)} messages):")
            for msg in self.state.history:
                role = "You" if msg.role == "user" else msg.agent_name or msg.role
                print(f"   [{role}] {msg.content[:60]}...")
        else:
            print(f"❓ Unknown command: {cmd}")
    
    def _process_input(self, user_input: str):
        """Process user input based on current stage."""
        # Add user message
        self.add_message("user", user_input)
        
        stage = self.state.current_stage
        
        # If in PM stage or needs clarification - always send to PM
        if stage == "pm" or self.state.needs_clarification:
            self._run_pm_stage(user_input)
        else:
            # Check if user is asking a new question or wants to continue
            if self._is_new_question(user_input):
                # User has a new question - send back to PM
                print("   🔄 Detected new question, routing to PM...")
                self.state.current_stage = "pm"
                self._run_pm_stage(user_input)
            elif user_input.lower() in ["", "continue", "next", "ok", "yes", "y"]:
                # User wants to continue the pipeline
                self._run_next_stage(stage)
            else:
                # Ambiguous - ask user
                print(f"\n❓ Do you want to:")
                print(f"   1. Ask PM about '{user_input[:30]}...' (type 'ask' or '1')")
                print(f"   2. Continue to {stage} (type 'continue' or '2')")
                choice = input("   Your choice: ").strip().lower()
                
                if choice in ["1", "ask", "pm", "question"]:
                    self.state.current_stage = "pm"
                    self._run_pm_stage(user_input)
                else:
                    self._run_next_stage(stage)
    
    def _is_new_question(self, text: str) -> bool:
        """Check if user input is a new question (not continue command)."""
        text_lower = text.lower().strip()
        
        # Keywords that indicate a question
        question_indicators = [
            "?", "có không", "là gì", "what", "how", "why", "where", "when",
            "tại sao", "làm sao", "bao nhiêu", "có bao", "explain", "show",
            "list", "tell me", "describe", "db", "database", "table"
        ]
        
        # Keywords that indicate continue
        continue_indicators = [
            "continue", "next", "ok", "yes", "tiếp", "proceed", "go", "run"
        ]
        
        # Check if it's a question
        for indicator in question_indicators:
            if indicator in text_lower:
                return True
        
        # Check if it's a continue command
        for indicator in continue_indicators:
            if text_lower.startswith(indicator) or text_lower == indicator:
                return False
        
        # Default: if it's more than a few words, probably a question
        return len(text.split()) > 3
    
    def _run_next_stage(self, current_stage: str):
        """Run the appropriate stage."""
        if current_stage == "navigator":
            self._run_navigator_stage()
        elif current_stage == "architect":
            self._run_architect_stage()
        else:
            print(f"Stage {current_stage} not yet implemented.")
    
    def _run_pm_stage(self, user_input: str):
        """Run PM agent with user input."""
        try:
            # Build context from history if this is a clarification
            context = ""
            if self.state.needs_clarification and len(self.state.history) > 2:
                # Get previous PM result summary
                for msg in reversed(self.state.history):
                    if msg.agent_name == "pm":
                        context = f"Previous analysis: {msg.content[:500]}\n\nUser clarification: "
                        break
            
            result = self.orchestrator.run_agent("pm", context + user_input)
            
            # Add agent response
            response_summary = result.task_summary
            if result.clarifications:
                response_summary += f"\n\nClarifications needed:\n" + "\n".join(f"- {q}" for q in result.clarifications)
            
            self.add_message("agent", response_summary, "pm")
            
            # Print result
            self._print_pm_result(result)
            
            # Check if needs clarification
            if result.needs_clarification or not result.is_complete:
                self.state.needs_clarification = True
                print("\n⚠️ Please answer the clarification questions above.")
            elif result.is_info_response:
                # Informational response - stay at PM stage for more questions
                self.state.needs_clarification = False
                self.state.current_stage = "pm"  # Stay at PM for Q&A
                print("\n✅ Answered! Feel free to ask more questions, or type 'build <feature>' to start development.")
            else:
                # Feature request with complete PRD - can proceed to Navigator
                self.state.needs_clarification = False
                self.state.current_stage = "navigator"
                self.state.pm_result = result.__dict__  # Save for later
                print("\n✅ PRD ready! Type 'continue' to proceed to Navigator, or ask more questions.")
            
            self._save()
            
        except Exception as e:
            self.add_message("system", f"Error: {e}")
            print(f"\n❌ Error: {e}")
    
    def _run_navigator_stage(self):
        """Run Navigator agent."""
        try:
            result = self.orchestrator.run_agent("navigator")
            
            self.add_message("agent", f"Found {len(result.found_items)} items. {result.analysis[:200]}", "navigator")
            
            print(f"\n🔍 Navigator found {len(result.found_items)} items.")
            print(f"Analysis: {result.analysis[:300]}...")
            
            self.state.current_stage = "architect"
            self._save()
            
            print("\n✅ Navigation complete! Type anything to continue to Architect.")
            
        except Exception as e:
            self.add_message("system", f"Error: {e}")
            print(f"\n❌ Error: {e}")
    
    def _run_architect_stage(self):
        """Run Architect agent."""
        try:
            result = self.orchestrator.run_agent("architect")
            
            self.add_message("agent", f"Plan: {result.summary}. {len(result.steps)} steps.", "architect")
            
            print(f"\n🏗️ Architect Plan:")
            print(f"Summary: {result.summary}")
            print(f"Steps: {len(result.steps)}")
            for step in result.steps[:5]:
                print(f"  {step}")
            
            self.state.current_stage = "engineer"
            self._save()
            
            print("\n✅ Planning complete!")
            
        except Exception as e:
            self.add_message("system", f"Error: {e}")
            print(f"\n❌ Error: {e}")
    
    def _print_pm_result(self, result):
        """Print PM result nicely."""
        print("\n" + "-"*50)
        print("📋 PM ANALYSIS")
        print("-"*50)
        print(f"\n📝 {result.task_summary}")
        print(f"\n📏 Scope: {result.scope}")
        
        if result.requirements:
            print(f"\n📋 Requirements:")
            for i, req in enumerate(result.requirements, 1):
                print(f"   {i}. {req}")
        
        # Show answer for informational responses
        if result.answer:
            print(f"\n💬 Answer:")
            print(result.answer)
        
        if result.related_features:
            print(f"\n🔗 Related:")
            for f in result.related_features:
                print(f"   • {f}")
        
        # Only show as "Questions" if PM is actually asking for clarification
        if result.clarifications and result.needs_clarification:
            print(f"\n❓ Clarifying Questions:")
            for q in result.clarifications:
                print(f"   • {q}")


# CLI entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Interactive SDLC Session")
    parser.add_argument("--codebase", "-c", required=True, help="Path to codebase")
    parser.add_argument("--session", "-s", help="Load specific session file")
    parser.add_argument("--quiet", "-q", action="store_true", help="Less verbose")
    
    args = parser.parse_args()
    
    session = SessionManager(
        args.codebase,
        session_file=args.session,
        verbose=not args.quiet
    )
    session.start_interactive()
