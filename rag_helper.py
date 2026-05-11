"""
RAG Helper Functions
This module contains all the functions needed for the RAG (Retrieval-Augmented Generation) system.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
import os
import pickle


class RAGSystem:
    """A complete RAG system for document processing and Q&A"""
    
    def __init__(self, embedding_model="OpenAI", llm_model="gpt-3.5-turbo"):
        """Initialize the RAG system"""
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model_name=llm_model, temperature=0)
        self.vector_db = None
        self.split_documents = None
        
    def load_and_split_documents(self, file_paths, chunk_size=200, chunk_overlap=50):
        """
        Load documents from file paths and split them into chunks
        
        Args:
            file_paths: List of file paths to load
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of split documents
        """
        all_documents = []
        
        # Load all documents
        for file_path in file_paths:
            try:
                loader = TextLoader(file_path)
                documents = loader.load()
                all_documents.extend(documents)
            except FileNotFoundError:
                print(f"Warning: File {file_path} not found")
                continue
        
        if not all_documents:
            return []
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        self.split_documents = text_splitter.split_documents(all_documents)
        return self.split_documents
    
    def create_vector_db(self, documents=None):
        """
        Create a FAISS vector database from documents
        
        Args:
            documents: List of documents to index (uses split_documents if None)
            
        Returns:
            FAISS vector database
        """
        docs = documents if documents is not None else self.split_documents
        
        if not docs:
            raise ValueError("No documents to index. Load and split documents first.")
        
        self.vector_db = FAISS.from_documents(docs, self.embeddings)
        return self.vector_db
    
    def save_vector_db(self, file_path="vector_db.pkl"):
        """Save the vector database to a pickle file"""
        if self.vector_db is None:
            raise ValueError("Vector database not created yet")
        
        with open(file_path, "wb") as f:
            pickle.dump(self.vector_db, f)
        print(f"Vector database saved to {file_path}")
    
    def load_vector_db(self, file_path="vector_db.pkl"):
        """Load a vector database from a pickle file"""
        with open(file_path, "rb") as f:
            self.vector_db = pickle.load(f)
        print(f"Vector database loaded from {file_path}")
        return self.vector_db
    
    def similarity_search(self, query, k=2):
        """
        Perform similarity search on the vector database
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        if self.vector_db is None:
            raise ValueError("Vector database not created or loaded")
        
        return self.vector_db.similarity_search(query, k=k)
    
    def ask_with_sources(self, question, k=2):
        """
        Answer a question using RAG with source documents
        
        Args:
            question: The question to answer
            k: Number of source documents to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        # Retrieve relevant documents
        relevant_docs = self.similarity_search(question, k=k)
        
        # Combine context
        context_parts = []
        sources = []
        
        for i, doc in enumerate(relevant_docs):
            context_parts.append(f"Source {i+1}: {doc.page_content}")
            source_name = doc.metadata.get('source', f'Document {i+1}')
            sources.append(source_name)
        
        context = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""Based on the following context, please answer the question:

Context:
{context}

Question: {question}

Answer:"""
        
        # Generate answer
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.llm.invoke(messages)
        
        return {
            'question': question,
            'answer': response.content,
            'sources': sources,
            'context': [doc.page_content for doc in relevant_docs]
        }


def create_sample_documents():
    """Create sample documents for learning RAG concepts"""
    
    documents_text = [
        """
        There are 6 female friends in 270 Sherman Ave which is in Connecticut state of USA. 
        Their names are Yashu, Navya, Maha, Rekha, Dams and Gowthami.
        They lives in the same appartment. They shares a great bond and helps each other emotionally, 
        mentally and be in every situation.
        """,
        
        """
        Yasaswi is a naughty girl and a kido. She loves to cook, dance, chill and multi tasker. 
        She loves beaches and a very good traveler.
        
        Navya is kind of matured and she do not like to go outdoor alot. She loves shopping and 
        expert in spending money on shopping.
        
        Maha is so beautiful and her fashion sense is too good. Top nouch in the group. 
        She keeps things so organised and clean.
        
        Rekha is non-sink queen. She loves to live in her own world. She is the topper of the group 
        yet fails to use brain sometimes.
        
        Dams love to gift everyone when ever some special occassion came up. And she loves to eat 
        food outside alot.
        
        Gowthami is the funniest person among the 6 friends. She likes akku(means Leaf in english language).
        """,
        
        """
        Yasaswi means - Sanskrit origin meaning "successful," "glorious," or "famous". 
        Can also mean "winner" or "one who achieves honor". One who is generous.

        Navya means - Sanskrit name meaning "new," "young," or "fresh". 
        Can also mean "praise-worthy" or "to be praised". Represents modernity and freshness.

        Maha Lakshmi - "Maha" means "great" or "supreme". "Lakshmi" is the Hindu goddess of wealth, 
        fortune, prosperity, beauty, and abundance. Together it means "the great goddess of wealth and prosperity". 
        One of the most revered names in Hindu tradition.

        Rekha means - Sanskrit origin meaning "line," "stripe," or "streak". 
        Can also mean "limit" or "boundary". Sometimes interpreted as referring to the lines on one's palm.

        Damini means - Sanskrit name meaning "lightning" or "electric". 
        Can also mean "self-controlled" or "subduer". Represents power, energy, and brightness.

        Gowthami means - Derived from "Gautam," meaning "descendant of sage Gautama". 
        Can also mean "river Godavari" (which is called Gautami Ganga). Represents wisdom and the flowing nature of knowledge.
        """,
        
        """
        'Navya' nick name is 'Navyaluu'
        'Yasaswi' nick name is 'Yashu'
        'Maha Lakshmi' nick name is 'Maha'
        'Rekha' nick name is 'Urekha'
        'Damini' nick name is 'Dams'
        'Gowthami' nick name is 'Gootham'
        """
    ]
    
    # Create sample document files
    for i, doc in enumerate(documents_text):
        with open(f"sample_doc_{i}.txt", "w") as f:
            f.write(doc.strip())
    
    return [f"sample_doc_{i}.txt" for i in range(len(documents_text))]
