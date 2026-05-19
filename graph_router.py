from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

class GraphState(TypedDict):
    """State for the conversation graph"""
    question: str
    answer: str
    sources: str
    route: str

def route_question(state: GraphState) -> Literal["rag_search", "general_chat"]:

    question = state["question"].lower()

    doc_keywords = [
        "document",
        "file",
        "resume",
        "cv",
        "according to",
        "what does",
        "mentions",
        "states",
        "find",
        "search",
        "who",
        "name",
        "study",
        "education",
        "skills",
        "experience",
        "project"
    ]

    if any(keyword in question for keyword in doc_keywords):
        return "rag_search"

    return "general_chat"

def rag_node(state: GraphState, rag_chain) -> GraphState:
    question = state["question"]

    # Check if RAG exists
    if rag_chain is None:
        return {
            "question": question,
            "answer": "Please upload and process documents first.",
            "sources": "",
            "route": "rag"
        }

    result = rag_chain.invoke({"query": question})

    answer = result.get("result", "No answer found")
    source_docs = result.get("source_documents", [])

    sources = ""
    if source_docs:
        sources = "\n\n".join([
            f"Source: {doc.metadata.get('source','Unknown')}\n"
            f"{doc.page_content[:200]}..."
            for doc in source_docs[:2]
        ])

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "route": "rag"
    }

def chat_node(state: GraphState, chat_llm) -> GraphState:
    """Handle general conversation"""
    question = state["question"]
    
    response = chat_llm.predict(question)
    
    return {
        "question": question,
        "answer": response,
        "sources": "",
        "route": "chat"
    }

def create_conversation_graph(rag_chain, chat_llm):
    """
    Create LangGraph for routing between RAG and chat
    """
    
    # Create the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("rag_search", lambda state: rag_node(state, rag_chain))
    workflow.add_node("general_chat", lambda state: chat_node(state, chat_llm))
    
    # Add conditional routing from start
    workflow.set_conditional_entry_point(
        route_question,
        {
            "rag_search": "rag_search",
            "general_chat": "general_chat"
        }
    )
    
    # Both nodes end the graph
    workflow.add_edge("rag_search", END)
    workflow.add_edge("general_chat", END)
    
    # Compile the graph
    app = workflow.compile()
    
    # Return a wrapper that handles the input format
    class GraphWrapper:
        def invoke(self, question: str):
            result = app.invoke({"question": question})
            return result
    
    return GraphWrapper()