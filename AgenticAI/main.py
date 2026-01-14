import gradio as gr
from pathlib import Path

# Local imports
from base import (
    setup_environment, embedding_model, tutor_personas, model_choices,
    PyPDFLoader, RecursiveCharacterTextSplitter, Chroma
)
from agent import build_graph, set_retriever

# Global retriever variable
retriever = None

# ---------------- GRADIO UI ----------------
def create_gradio_interface(tutor_graph):
    def tutor_response(user_question, persona, model_choice, temperature, top_k):
        if not user_question:
            updates = [gr.update(value="")] * 5
            updates.append(gr.update(value="⚠ Please enter a question."))
            yield tuple(updates)
            return

        # 1. Immediate status update
        yield (
            gr.update(value=""),   # Reformulated
            gr.update(value="🧠 Thinking... Please wait."),  # Answer placeholder
            gr.update(value=""),   # Exercise
            gr.update(value=""),   # Quiz
            gr.update(value=""),   # Summary
            gr.update(value="⏳ Processing your request...")  # Status
        )

        # 2. Run pipeline
        try:
            global retriever
            # ✅ just update k instead of reloading PDF
            retriever.search_kwargs["k"] = int(top_k)

            input_state = {
                "question": user_question,
                "persona": persona,
                "llm_choice": model_choice,
                "temperature": float(temperature),
                "top_k": int(top_k),
                "reformulated_question": "",
                "retrieved_context": "",
                "answer": "",
                "exercise": "",
                "quiz": "",
                "summary": "",
                "no_docs": False
            }

            final_state = tutor_graph.invoke(input_state)

            # 3. Final results
            yield (
                gr.update(value=final_state.get("reformulated_question", "")),
                gr.update(value=final_state.get("answer", "No answer found.")),
                gr.update(value=final_state.get("exercise", "No exercises generated.")),
                gr.update(value=final_state.get("quiz", "No quiz generated.")),
                gr.update(value=final_state.get("summary", "No summary generated.")),
                gr.update(value="✅ Done")
            )
        except Exception as e:
            error_message = f"⚠ Error: {str(e)}"
            yield (
                gr.update(value="Error"),
                gr.update(value=error_message),
                gr.update(value="Error"),
                gr.update(value="Error"),
                gr.update(value="Error"),
                gr.update(value="Status: Failed")
            )

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="AI Learning Companion") as demo:
        gr.Markdown("# 🎓 AI Learning Companion")

        with gr.Row():
            with gr.Column(scale=1):
                user_question = gr.Textbox(label="Your Question", lines=5)
                persona_selector = gr.Dropdown(
                    choices=list(tutor_personas.keys()),
                    value="Step-by-Step Tutor",
                    label="Persona"
                )
                model_selector = gr.Dropdown(
                    choices=model_choices,
                    value="Gemini-1.5-Flash (Google)",
                    label="LLM Choice"
                )
                temperature_slider = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.05, value=0.7, label="Temperature"
                )
                topk_slider = gr.Slider(
                    minimum=1, maximum=10, step=1, value=4, label="Retriever Top-k"
                )
                submit_btn = gr.Button("🚀 Generate", variant="primary")
                clear_btn = gr.Button("🗑 Clear")
                status_out = gr.Markdown("Status: Ready")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("📘 Explanation"):
                        answer_out = gr.Markdown()
                    with gr.Tab("📝 Practice & Quiz"):
                        exercise_out = gr.Markdown()
                        quiz_out = gr.Markdown()
                    with gr.Tab("📑 Summary"):
                        summary_out = gr.Markdown()
                        reformulated_out = gr.Markdown()

        outputs = [
            reformulated_out,
            answer_out,
            exercise_out,
            quiz_out,
            summary_out,
            status_out
        ]
        inputs = [
            user_question,
            persona_selector,
            model_selector,
            temperature_slider,
            topk_slider
        ]

        submit_btn.click(tutor_response, inputs, outputs)
        clear_btn.click(
            lambda: (
                gr.update(value=""), gr.update(value=""), gr.update(value=""),
                gr.update(value=""), gr.update(value=""), gr.update(value="Status: Cleared")
            ),
            outputs
        )

    return demo


# ---------------- MAIN ----------------
if __name__ == "__main__":
    setup_environment()
    pdf_path = Path("data/jesc101.pdf")
    if not pdf_path.exists():
        print("❌ PDF not found. Place jesc101.pdf in 'data' folder.")
    else:
        # ✅ Load and chunk once at startup
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(docs)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name="ai_tutor_google",
            persist_directory="./chroma_db_google"
        )

        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        
        # Set the retriever in agent.py
        set_retriever(retriever)

        tutor_graph = build_graph()
        app = create_gradio_interface(tutor_graph)
        print("🚀 Launching UI...")
        app.launch()