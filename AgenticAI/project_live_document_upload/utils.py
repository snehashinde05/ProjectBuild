"""
Utility functions for the AI Tutor System.
"""

import os
from dotenv import load_dotenv
import warnings

warnings.filterwarnings('ignore')


def setup_environment():
    """Loads environment variables for API keys."""
    load_dotenv()
    
    # LangSmith (Optional)
    os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "true")
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "AI-Tutor-Project")
    
    if not os.getenv("LANGCHAIN_API_KEY"):
        print("Warning: LANGSMITH_API_KEY not found. Tracing is disabled.")

    # Google Gemini
    if os.getenv("GOOGLE_API_KEY"):
        print("✅ Google API key loaded for Gemini models.")
    else:
        print("⚠️ Warning: GOOGLE_API_KEY not found. The 'gemini-flash' option will not work.")


def check_dependencies():
    """Check if all required dependencies are installed."""
    # Map of package names to their import names
    package_mapping = {
        'gradio': 'gradio',
        'langchain': 'langchain',
        'langchain_community': 'langchain_community',
        'langchain_ollama': 'langchain_ollama',
        'langchain_google_genai': 'langchain_google_genai',
        'langgraph': 'langgraph',
        'chromadb': 'chromadb',
        'pypdf': 'pypdf',
        'pydantic': 'pydantic',
        'python-dotenv': 'dotenv'
    }
    
    missing_packages = []
    
    for package, import_name in package_mapping.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print(f"Install with: pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ All required packages are installed.")
    return True


def print_startup_message():
    """Print a startup message with system information."""
    print("="*50)
    print("🎓 AI Tutor System Starting Up")
    print("="*50)
    print("Features:")
    print("- Multi-agent system (QA + Quiz generation)")
    print("- RAG with PDF document processing")
    print("- Multiple LLM providers (Ollama, Gemini)")
    print("- Conversational memory")
    print("- Interactive Gradio interface")
    print("="*50)