import os
import streamlit as st
from keys import key
from rag_helper import RAGSystem, create_sample_documents

# Set up API key
os.environ['OPENAI_API_KEY'] = key

st.set_page_config(page_title="RAG Learning System", layout="wide")

st.title("📚 RAG Learning System")
st.markdown("Learn how Retrieval-Augmented Generation (RAG) works with an interactive interface")

# Sidebar
st.sidebar.title("Setup")

# Initialize RAG system in session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = RAGSystem()
    st.session_state.documents_loaded = False

# Step 1: Load Documents
st.sidebar.subheader("Step 1: Load Documents")
if st.sidebar.button("📥 Create Sample Documents"):
    with st.spinner("Creating sample documents..."):
        file_paths = create_sample_documents()
        st.sidebar.success(f"✅ Created {len(file_paths)} sample documents")

if st.sidebar.button("🔄 Load & Process Documents"):
    with st.spinner("Loading and processing documents..."):
        try:
            file_paths = [f"sample_doc_{i}.txt" for i in range(4)]
            split_docs = st.session_state.rag_system.load_and_split_documents(file_paths)
            st.session_state.documents_loaded = True
            st.sidebar.success(f"✅ Loaded and split into {len(split_docs)} chunks")
        except Exception as e:
            st.sidebar.error(f"❌ Error: {str(e)}")

# Step 2: Create Vector Database
st.sidebar.subheader("Step 2: Create Vector DB")
if st.sidebar.button("🗂️ Create Vector Database"):
    if not st.session_state.documents_loaded:
        st.sidebar.error("Please load documents first!")
    else:
        with st.spinner("Creating vector database..."):
            try:
                st.session_state.rag_system.create_vector_db()
                st.session_state.rag_created = True
                st.sidebar.success("✅ Vector database created successfully!")
            except Exception as e:
                st.sidebar.error(f"❌ Error: {str(e)}")

# Step 3: Ask Questions
st.sidebar.subheader("Step 3: Ask Questions")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Ask a Question")
    
    # Example questions
    example_questions = [
        "Where do the six friends live?",
        "What are the names of all six friends?",
        "What is special about Maha?",
        "What do the names mean?",
    ]
    
    question = st.text_input(
        "Enter your question about the documents:",
        placeholder="Type your question here...",
    )
    
    if st.button("🔍 Get Answer"):
        if not st.session_state.documents_loaded:
            st.error("❌ Please load documents first using the sidebar!")
        elif question.strip():
            with st.spinner("Searching documents and generating answer..."):
                try:
                    result = st.session_state.rag_system.ask_with_sources(question)
                    
                    # Display answer
                    st.success("✅ Answer Generated!")
                    st.markdown("### Answer:")
                    st.write(result['answer'])
                    
                    # Display sources
                    st.markdown("### Sources Used:")
                    for i, source in enumerate(result['sources'], 1):
                        st.caption(f"{i}. {source}")
                    
                    # Show context
                    with st.expander("📖 View Context Used"):
                        for i, context in enumerate(result['context'], 1):
                            st.markdown(f"**Source {i}:**")
                            st.text(context)
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question!")

with col2:
    st.markdown("### 📝 Example Questions")
    for question in example_questions:
        if st.button(f"Ask: {question[:30]}..."):
            st.session_state.example_query = question

st.markdown("---")

# Information section
with st.expander("ℹ️ How RAG Works"):
    st.markdown("""
    **RAG (Retrieval-Augmented Generation)** is a technique that combines:
    
    1. **Retrieval**: Find relevant documents from a knowledge base
    2. **Augmentation**: Use those documents as context
    3. **Generation**: Generate answers based on the context
    
    ### Process:
    1. **Load Documents**: Load text documents from files
    2. **Split**: Break documents into chunks for better retrieval
    3. **Embed**: Convert text to vector embeddings (semantic representation)
    4. **Store**: Store embeddings in a vector database (FAISS)
    5. **Retrieve**: When a question is asked, find similar documents
    6. **Generate**: Use the retrieved documents as context to generate answers
    
    ### Benefits:
    - ✅ Answers are grounded in actual documents
    - ✅ Can cite sources
    - ✅ More accurate and reliable
    - ✅ Reduces hallucination
    """)

with st.expander("🔧 Technical Details"):
    st.markdown("""
    - **Embedding Model**: OpenAI Embeddings
    - **Vector Database**: FAISS (Facebook AI Similarity Search)
    - **Language Model**: GPT-3.5-Turbo
    - **Chunk Size**: 200 characters with 50 character overlap
    - **Temperature**: 0 (deterministic outputs)
    """)

st.sidebar.markdown("---")
st.sidebar.info("""
**Usage:**
1. Click "Create Sample Documents"
2. Click "Load & Process Documents"
3. Click "Create Vector Database"
4. Ask your questions!
""")
