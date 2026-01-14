import os
import getpass
from pathlib import Path
from typing import List, Dict, TypedDict, Optional, Type

# Environment loader
from dotenv import load_dotenv

# Pydantic
from pydantic.v1 import BaseModel, Field

# LangChain core
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Models
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings, ChatOllama

# LangGraph
from langgraph.graph import StateGraph, END

# ---------------- ENVIRONMENT ----------------
def setup_environment():
    """Load .env and configure keys."""
    load_dotenv(override=True)
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google API Key: ")
    if os.environ.get("LANGCHAIN_API_KEY"):
        print("✅ LangSmith tracing enabled.")
    else:
        print("⚠ LangSmith tracing not configured.")


# ---------------- PYDANTIC MODELS ----------------
class Explanation(BaseModel):
    explanation_text: str = Field(description="Step-by-step answer.")

class PracticeExercise(BaseModel):
    question: str
    sample_answer: str

class PracticeExercises(BaseModel):
    exercises: List[PracticeExercise]

class MultipleChoiceQuestion(BaseModel):
    question: str
    options: List[str]
    correct_answer_key: str

class Quiz(BaseModel):
    quiz_questions: List[MultipleChoiceQuestion]

class Summary(BaseModel):
    summary_text: str

# Input schema for Tutor
class TutorInput(BaseModel):
    question: str = Field(description="The student's question")
    persona: str = Field(description="Tutor persona style")
    model_name: str = Field(description="LLM choice")
    temperature: float = Field(default=0.7, description="LLM creativity level")
    top_k: int = Field(default=4, description="Number of chunks to retrieve")


# ---------------- MODEL SETUP ----------------
model_name_map = {
    "Llama-3.1-8B": "llama3.1:8b",          # Ollama local model
    "Gemini-1.5-Flash": "gemini-1.5-flash"  # Google Gemini
}

model_choices = [
    "Llama-3.1-8B (Local Ollama)",
    "Gemini-1.5-Flash (Google)"
]

# Embeddings (always Ollama)
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
embedding_model = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)

def get_llm(model_choice, temperature):
    base_name = model_choice.split(" ")[0]
    if "Ollama" in model_choice:
        return ChatOllama(
            model=model_name_map[base_name],
            temperature=temperature
        )
    elif "Google" in model_choice:
        return ChatGoogleGenerativeAI(
            model=model_name_map[base_name],
            temperature=temperature
        )
    else:
        raise ValueError(f"Invalid model choice: {model_choice}")

# ---------------- DATA LOADING ----------------
def load_and_process_pdf(pdf_path: str, embedding_model, top_k: int):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="ai_tutor_google",
        persist_directory="./chroma_db_google"
    )
    print(f"✅ Loaded {len(docs)} pages into {len(chunks)} chunks.")
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


# ---------------- STATE ----------------
class TutorState(TypedDict):
    question: str
    persona: str
    llm_choice: str
    temperature: float
    top_k: int
    reformulated_question: str
    retrieved_context: str
    answer: str
    exercise: str
    quiz: str
    summary: str
    no_docs: Optional[bool]


# ---------------- HELPERS ----------------
def format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

tutor_personas = {
    "Step-by-Step Tutor": "Explain clearly in steps.",
    "Enthusiastic Coach": "Be motivating and positive.",
    "Socratic Guide": "Answer with guiding questions.",
    "Concise Expert": "Give direct, precise answers."
}