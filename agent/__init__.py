"""
Multi-Agent System (MAS) for Code Intelligence.

Structure:
    agent/
    ├── facade/           # Context OS access
    │   └── context_os.py # ContextOSFacade
    ├── shared/           # Inter-agent communication
    │   ├── context.py    # SharedContext  
    │   └── types.py      # Common types
    └── agents/           # Agent implementations
        └── base.py       # BaseAgent

Usage:
    from facade import ContextOSFacade
    from shared import SharedContext
    from agents import BaseAgent
"""

__version__ = "0.1.0"
