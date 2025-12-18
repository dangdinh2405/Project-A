"""
Shared Context for Multi-Agent Collaboration.

Provides a shared memory space for agents to exchange information
during collaborative workflows.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
from datetime import datetime


class MessageType(Enum):
    """Type of inter-agent message."""
    NAVIGATION_RESULT = "navigation_result"
    PLAN = "plan"
    CODE_CHANGE = "code_change"
    QA_RESULT = "qa_result"
    ERROR = "error"
    INFO = "info"


@dataclass
class Message:
    """Message between agents."""
    sender: str
    receiver: str
    type: MessageType
    content: Any
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "type": self.type.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat()
        }


class SharedContext:
    """
    Shared context for multi-agent collaboration.
    
    Allows agents to:
    - Store and retrieve navigation results
    - Share architecture plans
    - Track code changes
    - Exchange QA feedback
    - Maintain conversation history
    
    Example:
        context = SharedContext()
        
        # Navigator stores results
        context.set_navigation_result(nav_result)
        
        # Architect reads and plans
        nav = context.get_navigation_result()
        context.set_plan(architecture_plan)
        
        # Engineer reads plan
        plan = context.get_plan()
    """
    
    def __init__(self):
        self._navigation_result: Optional[Any] = None
        self._plan: Optional[Any] = None
        self._code_changes: List[Any] = []
        self._qa_result: Optional[Any] = None
        self._messages: List[Message] = []
        self._data: Dict[str, Any] = {}
    
    # ========== NAVIGATION ==========
    
    def set_navigation_result(self, result: Any):
        """Store navigation result from Navigator agent."""
        self._navigation_result = result
    
    def get_navigation_result(self) -> Optional[Any]:
        """Get navigation result."""
        return self._navigation_result
    
    def has_navigation_result(self) -> bool:
        """Check if navigation result exists."""
        return self._navigation_result is not None
    
    # ========== PLANNING ==========
    
    def set_plan(self, plan: Any):
        """Store refactoring/implementation plan from Architect."""
        self._plan = plan
    
    def get_plan(self) -> Optional[Any]:
        """Get current plan."""
        return self._plan
    
    def has_plan(self) -> bool:
        """Check if plan exists."""
        return self._plan is not None
    
    # ========== CODE CHANGES ==========
    
    def add_code_change(self, change: Any):
        """Add a code change from Engineer."""
        self._code_changes.append(change)
    
    def add_code_changes(self, changes: List[Any]):
        """Add multiple code changes."""
        self._code_changes.extend(changes)
    
    def get_code_changes(self) -> List[Any]:
        """Get all code changes."""
        return self._code_changes.copy()
    
    def clear_code_changes(self):
        """Clear code changes (after successful QA)."""
        self._code_changes.clear()
    
    # ========== QA FEEDBACK ==========
    
    def set_qa_result(self, result: Any):
        """Store QA result."""
        self._qa_result = result
    
    def get_qa_result(self) -> Optional[Any]:
        """Get QA result."""
        return self._qa_result
    
    def has_qa_result(self) -> bool:
        """Check if QA result exists."""
        return self._qa_result is not None
    
    def qa_passed(self) -> bool:
        """Check if QA passed."""
        if self._qa_result is None:
            return False
        if hasattr(self._qa_result, 'passed'):
            return self._qa_result.passed
        return False
    
    # ========== MESSAGING ==========
    
    def send_message(
        self, 
        sender: str, 
        receiver: str, 
        msg_type: MessageType, 
        content: Any
    ):
        """Send message between agents."""
        msg = Message(
            sender=sender,
            receiver=receiver,
            type=msg_type,
            content=content
        )
        self._messages.append(msg)
    
    def get_messages(
        self, 
        receiver: Optional[str] = None,
        msg_type: Optional[MessageType] = None
    ) -> List[Message]:
        """Get messages, optionally filtered."""
        result = self._messages
        
        if receiver:
            result = [m for m in result if m.receiver == receiver]
        
        if msg_type:
            result = [m for m in result if m.type == msg_type]
        
        return result
    
    def get_conversation(self) -> List[Message]:
        """Get full conversation history."""
        return self._messages.copy()
    
    # ========== GENERIC DATA ==========
    
    def set(self, key: str, value: Any):
        """Store arbitrary data."""
        self._data[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get arbitrary data."""
        return self._data.get(key, default)
    
    def has(self, key: str) -> bool:
        """Check if key exists."""
        return key in self._data
    
    # ========== UTILITY ==========
    
    def clear(self):
        """Clear all shared context."""
        self._navigation_result = None
        self._plan = None
        self._code_changes.clear()
        self._qa_result = None
        self._messages.clear()
        self._data.clear()
    
    def summary(self) -> Dict[str, Any]:
        """Get summary of current context state."""
        return {
            "has_navigation": self._navigation_result is not None,
            "has_plan": self._plan is not None,
            "code_changes_count": len(self._code_changes),
            "has_qa_result": self._qa_result is not None,
            "qa_passed": self.qa_passed(),
            "message_count": len(self._messages),
            "data_keys": list(self._data.keys())
        }
