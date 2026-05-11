# RAG Learning Project

An interactive Streamlit application that teaches Retrieval-Augmented Generation (RAG) concepts through hands-on learning.

## Overview

This project provides a complete learning experience for understanding RAG systems. It walks you through the entire process:
1. Loading and processing documents
2. Creating vector embeddings
3. Building a vector database
4. Performing semantic searches
5. Generating answers with source citations

## What is RAG?

**RAG (Retrieval-Augmented Generation)** combines:
- **Retrieval**: Find relevant documents from a knowledge base
- **Augmentation**: Use those documents as context
- **Generation**: Generate answers based on the context

This approach makes LLMs more accurate, reduces hallucination, and allows source citations.

## Features

- 📥 **Load Documents**: Create and load sample documents about friends
- 🔄 **Process Documents**: Automatically split documents into optimal chunks
- 🗂️ **Create Vector Database**: Build FAISS vectors for semantic search
- 🔍 **Interactive Q&A**: Ask questions and get answers with source citations
- 📖 **Context Viewer**: See the actual documents used for generating answers
- ✅ **Example Questions**: Pre-built examples to try the system

## Project Structure

```
RAG_Learning_Project/
├── main.py                  # Streamlit web application
├── rag_helper.py           # RAG system implementation
├── keys.py                 # OpenAI API key
├── requirements.txt        # Project dependencies
├── README.md               # This file
└── sample_doc_*.txt        # Generated sample documents (created at runtime)
```

## Prerequisites

- Python 3.8+
- OpenAI API key with valid billing

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add your OpenAI API key to `keys.py`:
```python
key = "your_openai_api_key_here"
```

## Usage

Run the Streamlit application:
```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`

### Quick Start

1. **Create Sample Documents**
   - Click "📥 Create Sample Documents" in the sidebar
   - This creates 4 sample documents about 6 friends

2. **Load Documents**
   - Click "🔄 Load & Process Documents"
   - Documents are split into chunks of 200 characters with 50 character overlap
   - You'll see a confirmation showing the number of chunks created

3. **Create Vector Database**
   - Click "🗂️ Create Vector Database"
   - OpenAI embeddings are generated for each chunk
   - Documents are stored in a FAISS vector database for fast retrieval

4. **Ask Questions**
   - Type your question in the text input
   - Click "🔍 Get Answer"
   - View the answer, sources, and context

## How It Works

### Step 1: Document Loading
- Loads text files using LangChain's TextLoader
- Multiple documents can be loaded simultaneously

### Step 2: Document Splitting
- Uses RecursiveCharacterTextSplitter
- Default: 200 character chunks with 50 character overlap
- Ensures semantic coherence of chunks

### Step 3: Embedding Creation
- Uses OpenAI's embedding model (text-embedding-3-small)
- Converts text into 1536-dimensional vectors
- Captures semantic meaning of text

### Step 4: Vector Database
- Uses FAISS (Facebook AI Similarity Search)
- Efficiently indexes and searches embeddings
- Enables fast semantic similarity search

### Step 5: Query Processing
1. User asks a question
2. Question is converted to embeddings (same model as documents)
3. FAISS finds k most similar documents (default k=2)
4. Retrieved documents are used as context
5. GPT-3.5-Turbo generates answer based on context

### Step 6: Answer Generation
- System prompt: "You are a helpful assistant that answers questions based on the provided context."
- Temperature: 0 (deterministic, reliable outputs)
- Sources are tracked and displayed

## Sample Documents

The project includes 4 sample documents about 6 friends:

1. **Document 1**: Introduction to the friends and their location
2. **Document 2**: Personality traits of each friend
3. **Document 3**: Meaning of their names
4. **Document 4**: Their nicknames

These documents are perfect for learning RAG as they're:
- Small enough to understand
- Rich enough for meaningful retrieval
- Well-structured for semantic search

## Example Questions to Try

- "Where do the six friends live?"
- "What are the names of all six friends?"
- "What is special about Maha?"
- "What do the names mean?"
- "Who is Damini?"
- "List all the nicknames"

## Key Components

### RAGSystem Class
The main class that manages the entire RAG pipeline:

```python
rag_system = RAGSystem()

# Load and split documents
documents = rag_system.load_and_split_documents(file_paths)

# Create vector database
rag_system.create_vector_db()

# Ask questions with sources
result = rag_system.ask_with_sources("Your question here")
```

### Main Methods
- `load_and_split_documents()`: Load and chunk documents
- `create_vector_db()`: Create FAISS vector database
- `similarity_search()`: Search for similar documents
- `ask_with_sources()`: Get answers with source attribution
- `save_vector_db()`: Persist database to file
- `load_vector_db()`: Load saved database

## Configuration

### Chunk Parameters
Edit in `rag_helper.py`:
```python
chunk_size = 200      # Size of each chunk
chunk_overlap = 50    # Overlap between chunks
```

### Search Parameters
```python
k = 2  # Number of documents to retrieve
```

### LLM Parameters
```python
temperature = 0    # 0 = deterministic, 1 = creative
model = "gpt-3.5-turbo"
```

## API Costs

- Document embedding: ~$0.00001 per 1K tokens
- Q&A generation: ~$0.0005 per 1K tokens

Typical usage: $0.02-$0.05 per 10 questions with sample documents

## Common Issues

### Import Errors
```bash
pip install -r requirements.txt
pip install --upgrade langchain-openai langchain-community
```

### API Key Error
- Ensure `keys.py` contains your valid OpenAI API key
- Check that your OpenAI account has active billing

### No Documents Found
- Click "Create Sample Documents" first
- Check that sample_doc_*.txt files exist in the working directory

### Vector Database Error
- Ensure documents are loaded first ("Load & Process Documents")
- Check that FAISS is installed: `pip install faiss-cpu`

## Performance Tips

1. **Optimize Chunk Size**: Larger chunks = better context but slower search
2. **Adjust k Value**: More results = slower but potentially better answers
3. **Use Temperature 0**: For consistent, reliable answers
4. **Batch Questions**: Reuse vector database instead of recreating it

## Comparison with Production Systems

| Feature | This Project | Production (Equity News Tool) |
|---------|-------------|------------------------------|
| **UI** | Interactive Streamlit | Streamlit with file storage |
| **Data Source** | Sample documents | Live news URLs |
| **Purpose** | Learning | News research |
| **Persistence** | Session-based | Saves FAISS to .pkl |
| **Scale** | Small (4 documents) | Large (unlimited URLs) |

## Next Steps

After mastering this project:
1. Modify sample documents to your own data
2. Try with larger document sets
3. Experiment with different chunk sizes and k values
4. Explore the [Equity News Research Tool](../Equity_News_Research_Tool/) for production RAG
5. Build your own RAG application

## Further Reading

- [LangChain RAG Guide](https://python.langchain.com/docs/expression_language/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)
- [Streamlit Docs](https://docs.streamlit.io/)

## Notes

- Keep your API key secure - never commit `keys.py` to version control
- Sample documents are generated at runtime
- Vector database is session-persistent (expires when Streamlit app restarts)
- For persistent storage, use the `save_vector_db()` method

## License

Educational project for learning purposes.

## Support

To troubleshoot issues:
1. Check the error messages in the Streamlit interface
2. Verify all dependencies are installed
3. Ensure API key is valid and has billing enabled
4. Review the technical details in the expandable sections
