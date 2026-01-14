"""
Advanced RAG System for document processing and retrieval.
"""

from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import FEW_SHOT_EXAMPLES


class RAGSystem:
    """Advanced RAG with few-shot prompting."""
    
    def __init__(self, llm_manager):
        self.llm_manager = llm_manager
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")
        self.vector_store = None
        self.retriever = None
        self.few_shot_examples = FEW_SHOT_EXAMPLES
    
    def process_pdf(self, file_path: str) -> str:
        """Process a PDF file for the knowledge base."""
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            if not documents:
                return "❌ No content found in the PDF."
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, 
                chunk_overlap=200, 
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            chunks = text_splitter.split_documents(documents)
            
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name=f"tutor_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                persist_directory="./chroma_db"
            )
            
            self.retriever = self.vector_store.as_retriever(
                search_type="mmr", 
                search_kwargs={"k": 4, "fetch_k": 8}
            )
            
            return f"✅ Processed {len(documents)} pages into {len(chunks)} chunks."
            
        except Exception as e:
            return f"❌ PDF Processing Error: {str(e)}"
    
    def search_context(self, query: str) -> str:
        """Retrieve relevant context for a query."""
        if not self.retriever:
            return "No knowledge base has been loaded. Please upload a PDF."
        
        try:
            docs = self.retriever.invoke(query)
            if not docs:
                return "No relevant information was found in the document for your query."
            
            context_parts = [f"[Source {i+1}] {doc.page_content}" for i, doc in enumerate(docs)]
            return "\n\n".join(context_parts)
            
        except Exception as e:
            return f"Search Error: {str(e)}"