"""
Multi-Agent System for the AI Tutor.
"""

from typing import Dict, Any
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from config import TutorState, PERSONAS


class AITutorAgents:
    """Defines the agents for the AI Tutor system."""
    
    def __init__(self, llm_manager, rag_system):
        self.llm_manager = llm_manager
        self.rag_system = rag_system
        self.personas = PERSONAS
    
    def supervisor_agent(self, state: TutorState) -> Dict[str, Any]:
        """Routes the user query to the appropriate specialist agent."""
        user_query = state["messages"][-1].content.lower()
        if any(word in user_query for word in ["quiz", "test", "question", "practice"]):
            return {"current_agent": "quiz_agent"}
        else:
            return {"current_agent": "qa_agent"}
    
    def qa_agent(self, state: TutorState) -> Dict[str, Any]:
        """Handles general questions and answers using the RAG system."""
        user_query = state["messages"][-1].content
        context = self.rag_system.search_context(user_query)
        
        if "No knowledge base" in context:
            return {"messages": [AIMessage(content="Please upload a PDF document first.")]}
        
        persona_instruction = self.personas.get(state["persona"], self.personas["Friendly Tutor"])
        prompt = ChatPromptTemplate.from_template(
            "{few_shot_examples}\n\n{persona_instruction}\n\n"
            "User Question: {question}\nContext: {context}\n\n"
            "Provide a clear, educational response based on the context:"
        )
        
        try:
            llm_config = state.get("llm_config", {})
            llm = self.llm_manager.get_llm(
                provider=llm_config.get("provider", "ollama"),
                temperature=llm_config.get("temperature", 0.1),
                top_p=llm_config.get("top_p", 0.9),
                top_k=llm_config.get("top_k", 40)
            )
            
            chain = prompt | llm | StrOutputParser()
            response = chain.invoke({
                "few_shot_examples": self.rag_system.few_shot_examples,
                "persona_instruction": persona_instruction,
                "question": user_query,
                "context": context
            })
            return {"messages": [AIMessage(content=response)]}
            
        except Exception as e:
            return {"messages": [AIMessage(content=f"Error during response generation: {str(e)}")]}

    def quiz_agent(self, state: TutorState) -> Dict[str, Any]:
        """Generates a quiz question based on the document content."""
        user_query = state["messages"][-1].content
        topic = user_query.replace("quiz", "").strip() or "the document content"
        context = self.rag_system.search_context(topic)

        if "No knowledge base" in context:
            return {"messages": [AIMessage(content="Please upload a PDF document first to create a quiz.")]}

        quiz_prompt = ChatPromptTemplate.from_template(
            "Create one multiple-choice question about {topic} using this context:\n\n{context}\n\n"
            "Format it exactly like this:\n**Question:** [Your question]\n\n"
            "**Options:**\nA) [Option 1]\nB) [Option 2]\nC) [Option 3]\nD) [Option 4]\n\n"
            "**Answer:** [Correct Letter]\n**Explanation:** [Brief reason why it's correct]"
        )

        try:
            llm_config = state.get("llm_config", {})
            llm = self.llm_manager.get_llm(
                provider=llm_config.get("provider", "ollama"),
                temperature=llm_config.get("temperature", 0.3)  # More creative for quizzes
            )
            
            chain = quiz_prompt | llm | StrOutputParser()
            quiz_content = chain.invoke({"topic": topic, "context": context})
            response = f"📝 **Quiz on {topic}**\n\n{quiz_content}"
            return {"messages": [AIMessage(content=response)]}

        except Exception as e:
            return {"messages": [AIMessage(content=f"Quiz generation error: {str(e)}")]}


def create_workflow(agents: AITutorAgents) -> StateGraph:
    """Creates and compiles the LangGraph workflow."""
    workflow = StateGraph(TutorState)
    
    # Add nodes
    workflow.add_node("supervisor", agents.supervisor_agent)
    workflow.add_node("qa_agent", agents.qa_agent)
    workflow.add_node("quiz_agent", agents.quiz_agent)
    
    # Set entry point
    workflow.set_entry_point("supervisor")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "supervisor",
        lambda x: x["current_agent"],
        {"qa_agent": "qa_agent", "quiz_agent": "quiz_agent"}
    )
    
    # Add terminal edges
    workflow.add_edge("qa_agent", END)
    workflow.add_edge("quiz_agent", END)
    
    return workflow.compile()