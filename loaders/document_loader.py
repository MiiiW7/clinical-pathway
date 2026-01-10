"""
Document Loader Module
Handles loading and extracting text from various document formats (PDF, TXT, etc.)
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader

# Try to import from the correct package based on langchain version
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Fallback for older versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter


class DocumentLoader:
    """
    Document loader class for loading and processing documents
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize document loader
        
        Args:
            data_dir: Directory containing documents to load
        """
        self.data_dir = Path(data_dir)
        self.supported_extensions = ['.pdf', '.txt', '.md']
        
    def get_all_documents(self) -> List[Path]:
        """
        Get all supported documents from data directory
        
        Returns:
            List of document paths
        """
        documents = []
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
            
        for ext in self.supported_extensions:
            documents.extend(self.data_dir.glob(f"*{ext}"))
            
        return documents
    
    def load_pdf(self, file_path: Path) -> Dict:
        """
        Load and extract text from PDF file
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Dictionary containing file info and extracted text
        """
        try:
            loader = PyPDFLoader(str(file_path))
            pages = loader.load()
            
            # Extract text from all pages
            full_text = "\n\n".join([page.page_content for page in pages])
            
            return {
                "filename": file_path.name,
                "path": str(file_path),
                "type": "pdf",
                "num_pages": len(pages),
                "text": full_text,
                "success": True
            }
        except Exception as e:
            return {
                "filename": file_path.name,
                "path": str(file_path),
                "type": "pdf",
                "error": str(e),
                "success": False
            }
    
    def load_text_file(self, file_path: Path) -> Dict:
        """
        Load text from TXT or MD file
        
        Args:
            file_path: Path to text file
            
        Returns:
            Dictionary containing file info and text
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            return {
                "filename": file_path.name,
                "path": str(file_path),
                "type": file_path.suffix[1:],
                "text": text,
                "success": True
            }
        except Exception as e:
            return {
                "filename": file_path.name,
                "path": str(file_path),
                "type": file_path.suffix[1:],
                "error": str(e),
                "success": False
            }
    
    def load_document(self, file_path: Path) -> Dict:
        """
        Load document based on file type
        
        Args:
            file_path: Path to document
            
        Returns:
            Dictionary containing document info and content
        """
        if file_path.suffix == '.pdf':
            return self.load_pdf(file_path)
        elif file_path.suffix in ['.txt', '.md']:
            return self.load_text_file(file_path)
        else:
            return {
                "filename": file_path.name,
                "path": str(file_path),
                "error": f"Unsupported file type: {file_path.suffix}",
                "success": False
            }
    
    def load_all_documents(self) -> List[Dict]:
        """
        Load all documents from data directory
        
        Returns:
            List of dictionaries containing document info and content
        """
        documents = self.get_all_documents()
        results = []
        
        for doc_path in documents:
            result = self.load_document(doc_path)
            results.append(result)
            
        return results
    
    def chunk_text(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
        """
        Split text into chunks for processing
        
        Args:
            text: Text to split
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        chunks = text_splitter.split_text(text)
        return chunks


# Helper function for easy import
def load_documents(data_dir: str = "data") -> List[Dict]:
    """
    Convenience function to load all documents
    
    Args:
        data_dir: Directory containing documents
        
    Returns:
        List of loaded documents
    """
    loader = DocumentLoader(data_dir)
    return loader.load_all_documents()
