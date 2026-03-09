"""
RAG (Retrieval-Augmented Generation) Module
Handles vector storage, embeddings, and document retrieval
"""

import ollama
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from pathlib import Path


class RAGSystem:
    """
    RAG system for document retrieval and context generation
    """
    
    def __init__(
        self, 
        collection_name: str = "clinical_pathway_docs",
        embedding_model: str = "embeddinggemma:latest",
        persist_directory: str = "./chroma_db"
    ):
        """
        Initialize RAG system
        
        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: Ollama embedding model to use
            persist_directory: Directory to persist ChromaDB data
        """
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Clinical pathway documents"}
        )
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using Ollama
        
        Args:
            text: Text to embed
            
        Returns:
            List of embedding values
        """
        try:
            response = ollama.embeddings(
                model=self.embedding_model,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            raise Exception(f"Error generating embedding: {str(e)}")
    
    def add_documents(
        self, 
        texts: List[str], 
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ) -> Dict:
        """
        Add documents to vector store
        
        Args:
            texts: List of text chunks to add
            metadatas: Optional metadata for each chunk
            ids: Optional IDs for each chunk
            
        Returns:
            Dictionary with status and count
        """
        try:
            # Generate embeddings for all texts
            embeddings = [self.generate_embedding(text) for text in texts]
            
            # Generate IDs if not provided
            if ids is None:
                existing_count = self.collection.count()
                ids = [f"doc_{existing_count + i}" for i in range(len(texts))]
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas if metadatas else [{}] * len(texts),
                ids=ids
            )
            
            return {
                "success": True,
                "count": len(texts),
                "message": f"Added {len(texts)} documents to vector store"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def query(
        self, 
        query_text: str, 
        top_k: int = 3,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Query vector store for relevant documents
        
        Args:
            query_text: Query string
            top_k: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            Dictionary with query results
        """
        try:
            # Generate embedding for query
            query_embedding = self.generate_embedding(query_text)
            
            # Query collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            # Format results
            documents = []
            if results['documents'] and len(results['documents']) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    documents.append({
                        "text": doc,
                        "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                        "distance": results['distances'][0][i] if results['distances'] else None,
                        "id": results['ids'][0][i] if results['ids'] else None
                    })
            
            return {
                "success": True,
                "query": query_text,
                "results": documents,
                "count": len(documents)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_context_for_query(self, query_text: str, top_k: int = 3) -> str:
        """
        Get formatted context string for a query
        
        Args:
            query_text: Query string
            top_k: Number of context chunks to retrieve
            
        Returns:
            Formatted context string
        """
        result = self.query(query_text, top_k=top_k)
        
        if not result['success'] or not result['results']:
            return ""
        
        # Format context
        context_parts = []
        for i, doc in enumerate(result['results'], 1):
            context_parts.append(f"[Context {i}]\n{doc['text']}")
        
        return "\n\n".join(context_parts)
    
    def clear_collection(self) -> Dict:
        """
        Clear all documents from collection
        
        Returns:
            Dictionary with status
        """
        try:
            # Delete and recreate collection
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Clinical pathway documents"}
            )
            return {
                "success": True,
                "message": "Collection cleared successfully"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the vector store
        
        Returns:
            Dictionary with stats
        """
        try:
            count = self.collection.count()
            return {
                "success": True,
                "collection_name": self.collection_name,
                "document_count": count,
                "embedding_model": self.embedding_model
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


# Helper function for easy import
def create_rag_system(
    collection_name: str = "clinical_pathway_docs",
    embedding_model: str = "embeddinggemma:latest"
) -> RAGSystem:
    """
    Create and return a RAG system instance
    
    Args:
        collection_name: Name of the collection
        embedding_model: Embedding model to use
        
    Returns:
        RAGSystem instance
    """
    return RAGSystem(collection_name=collection_name, embedding_model=embedding_model)
