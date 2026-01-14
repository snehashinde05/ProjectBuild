"""
Dynamic LLM Manager for handling different LLM providers.
"""

import os
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI


class LLMManager:
    """Manages the selection and configuration of LLMs."""
    
    def get_llm(self, provider: str, temperature: float = 0.1, top_p: float = 0.9, top_k: int = 40):
        """Get an LLM instance based on the selected provider."""
        try:
            if provider == "ollama":
                return ChatOllama(
                    model="llama3.1:8b",
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    tags=["ai-tutor", "ollama"]
                )
            
            elif provider == "gemini-flash":
                google_api_key = os.getenv("GOOGLE_API_KEY")
                if not google_api_key:
                    raise ValueError("GOOGLE_API_KEY not found in environment variables.")
                
                return ChatGoogleGenerativeAI(
                    model="gemini-1.5-flash",
                    google_api_key=google_api_key,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    tags=["ai-tutor", "gemini-flash"]
                )
            
            else:
                raise ValueError(f"Unsupported provider: {provider}")

        except Exception as e:
            print(f"Error initializing LLM for provider '{provider}': {e}")
            print("Falling back to Ollama.")
            return ChatOllama(
                model="llama3.1:8b", 
                temperature=temperature, 
                tags=["ai-tutor", "fallback-ollama"]
            )