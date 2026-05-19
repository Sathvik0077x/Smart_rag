from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import tempfile
import os

def load_documents(uploaded_files):
    """Load and split documents from uploaded files"""
    documents = []
    
    for uploaded_file in uploaded_files:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Read file content
            if uploaded_file.name.endswith('.txt') or uploaded_file.name.endswith('.md'):
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    doc = Document(page_content=content, metadata={"source": uploaded_file.name})
                    documents.append(doc)
            elif uploaded_file.name.endswith('.pdf'):
                from PyPDF2 import PdfReader
                reader = PdfReader(tmp_path)
                for i, page in enumerate(reader.pages):
                    content = page.extract_text()
                    doc = Document(
                        page_content=content,
                        metadata={"source": uploaded_file.name, "page": i+1}
                    )
                    documents.append(doc)
        finally:
            os.unlink(tmp_path)
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    split_docs = text_splitter.split_documents(documents)
    
    return split_docs

def create_rag_chain(documents):
    """Create RAG chain with LangChain"""
    
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vectorstore = FAISS.from_documents(documents, embeddings)
    
    # Create LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )
    
    # Create retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    
    return qa_chain