"""
Gradio User Interface for the AI Tutor System.
"""

import gradio as gr
from langchain_core.messages import HumanMessage
from config import TutorState


class TutorInterface:
    """Handles the Gradio interface for the AI Tutor System."""
    
    def __init__(self, workflow, rag_system, memory_manager):
        self.workflow = workflow
        self.rag_system = rag_system
        self.memory_manager = memory_manager
    
    def chat_function(self, message, history, persona, llm_provider, temperature, top_p, top_k):
        """Main function to handle user interaction."""
        state = TutorState(
            messages=[HumanMessage(content=message)],
            persona=persona,
            llm_config={
                "provider": llm_provider,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k
            },
        )
        
        try:
            result = self.workflow.invoke(state)
            response = result["messages"][-1].content
            response_with_info = f"{response}\n\n*[Using {llm_provider}]*"
            self.memory_manager.add_to_memory("default_session", message, response)
        except Exception as e:
            response_with_info = f"An unexpected error occurred: {str(e)}"
        
        history.append([message, response_with_info])
        return "", history

    def create_interface(self):
        """Builds and returns the Gradio web interface."""
        
        with gr.Blocks(title="🎓 AI Tutor System", theme=gr.themes.Soft()) as app:
            gr.Markdown("# 🎓 AI Tutor System")
            
            with gr.Row():
                # Left column - Controls
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Upload Document")
                    file_upload = gr.File(label="Upload PDF", file_types=[".pdf"])
                    upload_status = gr.Textbox(label="Status", interactive=False)
                    
                    gr.Markdown("### 2. Configure Tutor")
                    llm_provider = gr.Dropdown(
                        choices=["ollama", "gemini-flash"],
                        value="ollama",
                        label="Select LLM Provider",
                        info="Choose between local (Ollama) or cloud (Gemini)."
                    )
                    persona = gr.Dropdown(
                        ["Friendly Tutor", "Expert", "Socratic"],
                        value="Friendly Tutor", 
                        label="Teaching Style"
                    )
                    
                    gr.Markdown("### 3. LLM Parameters")
                    temperature = gr.Slider(0.0, 1.5, value=0.2, step=0.1, label="Temperature")
                    top_p = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="Top-p")
                    top_k = gr.Slider(1, 100, value=40, step=1, label="Top-k")

                # Right column - Chat
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        height=600, 
                        label="Chat", 
                        avatar_images=(None, "🎓")
                    )
                    
                    with gr.Row():
                        msg_box = gr.Textbox(
                            placeholder="Ask a question or request a quiz...", 
                            scale=4, 
                            show_label=False
                        )
                        send_btn = gr.Button("Send", scale=1, variant="primary")
                    
                    gr.Examples(
                        [
                            "Explain the main concepts in this document.",
                            "Create a quiz about the key topics."
                        ],
                        inputs=msg_box
                    )
                    
                    clear_btn = gr.Button("Clear Chat")

            # Event Handlers
            file_upload.upload(self.rag_system.process_pdf, file_upload, upload_status)
            
            chat_inputs = [msg_box, chatbot, persona, llm_provider, temperature, top_p, top_k]
            chat_outputs = [msg_box, chatbot]
            
            msg_box.submit(self.chat_function, chat_inputs, chat_outputs)
            send_btn.click(self.chat_function, chat_inputs, chat_outputs)
            
            clear_btn.click(lambda: None, None, chatbot, queue=False)

        return app