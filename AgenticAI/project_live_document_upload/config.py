"""
Configuration and Pydantic models for the AI Tutor System.
"""

from typing import Dict, Any
from pydantic import BaseModel
from langgraph.graph import MessagesState


class LLMConfig(BaseModel):
    """LLM Configuration with generation parameters."""
    model: str = "llama3.1:8b"
    provider: str = "ollama"  # Default provider
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 40


class TutorState(MessagesState):
    """Enhanced MessagesState for the chatbot."""
    persona: str = "Friendly Tutor"
    llm_config: Dict[str, Any] = {"provider": "ollama", "temperature": 0.1, "top_p": 0.9, "top_k": 40}
    kb_initialized: bool = False
    current_agent: str = "qa_agent"


# Persona definitions
PERSONAS = {
    "Friendly Tutor": "You are an encouraging and supportive tutor. Use simple explanations and positive reinforcement.",
    "Expert": "You are a technical expert. Provide detailed, precise explanations and in-depth analysis.",
    "Socratic": "You are a guide who asks thought-provoking questions to help the user learn by discovering answers themselves.",
}

# Few-shot examples for RAG
FEW_SHOT_EXAMPLES = """
Examples of good educational responses:

Q: What is machine learning?
Context: ML is AI subset that learns from data
A: Machine learning is a branch of artificial intelligence that allows computers to learn from data without being explicitly programmed. Think of it like teaching a computer to recognize patterns, similar to how you learn to identify different types of animals.

Q: How does a neural network work? 
Context: Neural networks use interconnected nodes
A: A neural network operates like a simplified model of the human brain. It's made of interconnected nodes, or 'neurons', that process information and pass signals to each other, allowing the network to learn complex patterns from data.
"""