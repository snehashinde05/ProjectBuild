"""
Main entry point for the AI Tutor System.
"""

import sys
from utils import setup_environment, check_dependencies, print_startup_message
from llm_manager import LLMManager
from rag_system import RAGSystem
from memory import ConversationMemory
from agents import AITutorAgents, create_workflow
from ui import TutorInterface


def main():
    """Main function to set up and launch the application."""
    
    # Print startup message
    print_startup_message()
    
    # Check dependencies
    if not check_dependencies():
        print("Please install missing dependencies before running the application.")
        sys.exit(1)
    
    # Setup environment
    setup_environment()
    
    try:
        # Initialize core components
        print("🔧 Initializing components...")
        llm_manager = LLMManager()
        rag_system = RAGSystem(llm_manager)
        memory_manager = ConversationMemory()
        agents = AITutorAgents(llm_manager, rag_system)
        workflow = create_workflow(agents)
        
        print("✅ Components initialized successfully!")
        
        # Create and launch interface
        print("🚀 Launching Gradio interface...")
        interface = TutorInterface(workflow, rag_system, memory_manager)
        app = interface.create_interface()
        
        # Launch the app
        app.launch(
            inbrowser=True, 
            show_error=True,
            share=False,  # Set to True if you want a public link
            server_name="127.0.0.1",
            server_port=7860
        )
        
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()