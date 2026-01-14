from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

from base import (
    TutorState, get_llm, tutor_personas, format_docs,
    Explanation, PracticeExercises, Quiz, Summary
)

# Global retriever variable (will be set from main.py)
retriever = None

# ---------------- AGENTS ----------------
def question_understander(state: TutorState) -> TutorState:
    llm = get_llm(state["llm_choice"], state["temperature"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Reformulate the student's question for clarity."),
        ("human", "{question}")
    ])
    chain = prompt | llm | StrOutputParser()
    state["reformulated_question"] = chain.invoke({"question": state["question"]})
    return state

def retriever_agent(state: TutorState) -> TutorState:
    global retriever
    docs = retriever.invoke(state["reformulated_question"])
    if not docs:
        state.update({
            "retrieved_context": "",
            "answer": "❌ Sorry, this is not in the document/knowledge database.",
            "exercise": "No exercises.",
            "quiz": "No quiz.",
            "summary": "No summary.",
            "no_docs": True
        })
        return state
    state["retrieved_context"] = format_docs(docs)
    state["no_docs"] = False
    return state

def explainer_agent(state: TutorState) -> TutorState:
    if not state.get("retrieved_context"):
        return state
    llm = get_llm(state["llm_choice"], state["temperature"])
    persona_instruction = tutor_personas.get(state["persona"], tutor_personas["Step-by-Step Tutor"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{persona_instruction}\nAnswer only from context."),
        ("human", "[CONTEXT]\n{context}\n\n[QUERY]\n{question}")
    ])
    if "Gemini" in state["llm_choice"]:
        chain = prompt | llm.with_structured_output(Explanation)
        resp = chain.invoke({
            "context": state["retrieved_context"],
            "question": state["reformulated_question"],
            "persona_instruction": persona_instruction
        })
        state["answer"] = resp.explanation_text
    else:
        chain = prompt | llm | StrOutputParser()
        state["answer"] = chain.invoke({
            "context": state["retrieved_context"],
            "question": state["reformulated_question"],
            "persona_instruction": persona_instruction
        }).strip()
    return state

def exercise_generator(state: TutorState) -> TutorState:
    if not state.get("retrieved_context"):
        state["exercise"] = "No exercises."
        return state
    llm = get_llm(state["llm_choice"], state["temperature"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Generate two practice questions."),
        ("human", "{explanation}")
    ])
    if "Gemini" in state["llm_choice"]:
        chain = prompt | llm.with_structured_output(PracticeExercises)
        resp = chain.invoke({"explanation": state["answer"]})
        state["exercise"] = "\n".join([f"Q{i+1}: {ex.question}\nAns: {ex.sample_answer}" for i, ex in enumerate(resp.exercises)])
    else:
        chain = prompt | llm | StrOutputParser()
        state["exercise"] = chain.invoke({"explanation": state["answer"]}).strip()
    return state

def quiz_generator(state: TutorState) -> TutorState:
    if not state.get("retrieved_context"):
        state["quiz"] = "No quiz."
        return state
    llm = get_llm(state["llm_choice"], state["temperature"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Generate 3 MCQs with 4 options each and correct answer key."),
        ("human", "{explanation}")
    ])
    if "Gemini" in state["llm_choice"]:
        chain = prompt | llm.with_structured_output(Quiz)
        resp = chain.invoke({"explanation": state["answer"]})
        state["quiz"] = "\n".join([f"Q{i+1}: {q.question}\nOptions: {q.options}\nCorrect: {q.correct_answer_key}" for i,q in enumerate(resp.quiz_questions)])
    else:
        chain = prompt | llm | StrOutputParser()
        state["quiz"] = chain.invoke({"explanation": state["answer"]}).strip()
    return state

def summarization_agent(state: TutorState) -> TutorState:
    if not state.get("retrieved_context"):
        state["summary"] = "No summary."
        return state
    llm = get_llm(state["llm_choice"], state["temperature"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize into 3-4 sentences."),
        ("human", "{explanation}")
    ])
    if "Gemini" in state["llm_choice"]:
        chain = prompt | llm.with_structured_output(Summary)
        resp = chain.invoke({"explanation": state["answer"]})
        state["summary"] = resp.summary_text
    else:
        chain = prompt | llm | StrOutputParser()
        state["summary"] = chain.invoke({"explanation": state["answer"]}).strip()
    return state


# ---------------- GRAPH ----------------
def build_graph():
    graph = StateGraph(TutorState)
    graph.add_node("understand", question_understander)
    graph.add_node("retrieve", retriever_agent)
    graph.add_node("explain", explainer_agent)
    graph.add_node("exercise", exercise_generator)
    graph.add_node("quiz", quiz_generator)
    graph.add_node("summary", summarization_agent)
    graph.set_entry_point("understand")
    graph.add_edge("understand", "retrieve")
    graph.add_edge("retrieve", "explain")
    graph.add_edge("explain", "exercise")
    graph.add_edge("exercise", "quiz")
    graph.add_edge("quiz", "summary")
    graph.add_edge("summary", END)
    return graph.compile()

def set_retriever(ret):
    """Set the global retriever from main.py"""
    global retriever
    retriever = ret