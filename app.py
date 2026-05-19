import streamlit as st
from rag_system import create_rag_chain, load_documents
from graph_router import create_conversation_graph
from langchain_groq import ChatGroq
import os

st.set_page_config(page_title="Intelligent Document Assistant", page_icon="📚")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'rag_chain' not in st.session_state:
    st.session_state.rag_chain = None
if 'graph' not in st.session_state:
    st.session_state.graph = None

st.title("📚 Intelligent Document Assistant")
st.caption("Ask questions about your documents or chat normally")

# Sidebar for document upload
with st.sidebar:
    st.header("📁 Upload Documents")
    
    # API Key input
    groq_api_key = st.text_input("Groq API Key", type="password", 
                                  value=os.getenv("GROQ_API_KEY", ""))
    
    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key
    
    uploaded_files = st.file_uploader(
        "Upload text files",
        type=['txt', 'pdf', 'md'],
        accept_multiple_files=True
    )
    
    if uploaded_files and groq_api_key:
        if st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                try:
                    # Load and process documents
                    documents = load_documents(uploaded_files)
                    
                    # Create RAG chain
                    st.session_state.rag_chain = create_rag_chain(documents)
                    
                    # Create conversation graph
                    chat_llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
                    st.session_state.graph = create_conversation_graph(
    st.session_state.rag_chain if st.session_state.rag_chain else None,
    chat_llm
)
                    
                    
                    st.success(f"✅ Processed {len(documents)} document chunks!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if "sources" in message:
            with st.expander("📄 Sources"):
                st.write(message["sources"])

# Chat input
if prompt := st.chat_input("Ask a question..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.write(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        if st.session_state.graph is None:
            response = "Please upload and process documents first!"
            st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.graph.invoke(prompt)
                    
                    if isinstance(result, dict) and "answer" in result:
                        response = result["answer"]
                        sources = result.get("sources", "")
                    else:
                        response = str(result)
                        sources = ""
                    
                    st.write(response)
                    
                    message_data = {"role": "assistant", "content": response}
                    if sources:
                        with st.expander("📄 Sources"):
                            st.write(sources)
                        message_data["sources"] = sources
                    
                    st.session_state.messages.append(message_data)
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")