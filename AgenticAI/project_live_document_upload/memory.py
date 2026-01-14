"""
Conversational Memory Management for the AI Tutor System.
"""


class ConversationMemory:
    """Simple conversational memory with compression."""
    
    def __init__(self):
        self.sessions = {}
        self.max_messages = 10
    
    def add_to_memory(self, session_id: str, human_msg: str, ai_msg: str):
        """Add a conversation exchange to memory."""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        
        self.sessions[session_id].append({"human": human_msg, "ai": ai_msg})
        
        # Compress memory if it gets too long
        if len(self.sessions[session_id]) > self.max_messages:
            recent_history = self.sessions[session_id][-6:]
            summary = "Summarized previous conversation."
            self.sessions[session_id] = [{"human": "Previous context", "ai": summary}] + recent_history
    
    def get_session_history(self, session_id: str) -> list:
        """Get the conversation history for a session."""
        return self.sessions.get(session_id, [])
    
    def clear_session(self, session_id: str):
        """Clear the memory for a specific session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
    
    def get_all_sessions(self) -> list:
        """Get all active session IDs."""
        return list(self.sessions.keys())