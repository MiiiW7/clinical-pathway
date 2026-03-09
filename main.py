from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from datetime import datetime
import ollama
from loaders.document_loader import DocumentLoader
from loaders.rag_system import RAGSystem
from loaders.prompt_templates import prompt_manager, format_patient_data_for_prompt
from typing import Optional, Dict, Any

# Model untuk request chat
class ChatRequest(BaseModel):
    message: str
    model: str = "gemma3:4b"
    stream: bool = False
    template_name: Optional[str] = "default"  # nama template yang digunakan
    template_vars: Optional[Dict] = {}  # variabel tambahan untuk template
    patient_data: Optional[Dict[str, Any]] = None  # data pasien (akan diformat otomatis)
    clean_response: bool = True  # format response untuk readability

class ChatWithContextRequest(BaseModel):
    message: str
    model: str = "gemma3:4b"  # default model
    top_k: int = 3  # number of context chunks to retrieve
    template_name: Optional[str] = "clinical_pathway"  # default template untuk RAG
    template_vars: Optional[Dict] = {}  # variabel tambahan untuk template
    patient_data: Optional[Dict[str, Any]] = None  # data pasien (akan diformat otomatis)
    clean_response: bool = True  # format response untuk readability

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

app = FastAPI(
    title="Clinical Pathway API",
    description="API untuk sistem Clinical Pathway",
    version="1.0.0"
)

@app.get("/")
async def root():
    """
    Endpoint root - untuk testing dasar
    """
    return {
        "message": "Welcome to Clinical Pathway API",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/test/{item_id}")
async def test_with_param(item_id: int, q: str = None):
    """
    Test endpoint dengan parameter
    """
    result = {
        "item_id": item_id,
        "timestamp": datetime.now().isoformat()
    }
    if q:
        result["query"] = q
    return result


@app.post("/api/chat")
async def chat_with_llm(request: ChatRequest):
    """
    Endpoint untuk mengirim pertanyaan ke LLM menggunakan Ollama dengan prompt template
    
    Parameters:
    - message: Pertanyaan atau prompt yang ingin dikirim
    - model: Nama model yang akan digunakan (default: gemma3:4b)
    - stream: Apakah response streaming atau tidak (default: False)
    - template_name: Nama template yang digunakan (default: "default")
    - template_vars: Variabel tambahan untuk template (optional)
    """
    try:
        # Prepare template variables
        template_vars = request.template_vars or {}
        
        # Format patient data if provided
        if request.patient_data:
            formatted_patient_data = format_patient_data_for_prompt(request.patient_data)
            template_vars['patient_data'] = formatted_patient_data
        
        # Format prompt menggunakan template
        formatted = prompt_manager.format_prompt(
            template_name=request.template_name or "default",
            message=request.message,
            **template_vars
        )
        
        # Kirim request ke Ollama dengan system prompt
        messages = [
            {
                'role': 'system',
                'content': formatted['system_prompt'],
            },
            {
                'role': 'user',
                'content': formatted['user_prompt'],
            }
        ]
        
        response = ollama.chat(
            model=request.model,
            messages=messages,
            stream=request.stream
        )
        
        # Get response content
        response_content = response['message']['content']
        
        # Clean response if requested (default: True)
        if request.clean_response:
            # Replace escaped newlines with actual newlines for better readability
            response_content = response_content.replace('\\n', '\n')
            # Remove any other common escape sequences
            response_content = response_content.replace('\\t', '\t')
        
        return {
            "success": True,
            "model": request.model,
            "template_used": formatted['template_name'],
            "message": request.message,
            "response": response_content,
            "response_format": formatted.get('response_format'),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error communicating with Ollama: {str(e)}"
        )

@app.post("/api/chat-plain", response_class=PlainTextResponse)
async def chat_plain_text(request: ChatRequest):
    """
    Endpoint untuk chat yang mengembalikan plain text (bukan JSON)
    Lebih mudah dibaca di Postman atau browser
    
    Parameters sama seperti /api/chat
    """
    try:
        # Prepare template variables
        template_vars = request.template_vars or {}
        
        # Format patient data if provided
        if request.patient_data:
            formatted_patient_data = format_patient_data_for_prompt(request.patient_data)
            template_vars['patient_data'] = formatted_patient_data
        
        # Format prompt menggunakan template
        formatted = prompt_manager.format_prompt(
            template_name=request.template_name or "default",
            message=request.message,
            **template_vars
        )
        
        # Kirim request ke Ollama dengan system prompt
        messages = [
            {
                'role': 'system',
                'content': formatted['system_prompt'],
            },
            {
                'role': 'user',
                'content': formatted['user_prompt'],
            }
        ]
        
        response = ollama.chat(
            model=request.model,
            messages=messages,
            stream=request.stream
        )
        
        # Return plain text response
        return response['message']['content']
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error communicating with Ollama: {str(e)}"
        )


@app.get("/api/models")
async def list_models():
    """
    Endpoint untuk melihat daftar model yang tersedia di Ollama
    """
    try:
        models = ollama.list()
        return {
            "success": True,
            "models": models,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing models: {str(e)}"
        )

# Initialize document loader
doc_loader = DocumentLoader(data_dir="data")

# Initialize RAG system
rag_system = RAGSystem(
    collection_name="clinical_pathway_docs",
    embedding_model="embeddinggemma:latest",
    persist_directory="./chroma_db"
)

@app.get("/api/documents")
async def list_documents():
    """
    Endpoint untuk melihat daftar dokumen yang tersedia di folder data
    """
    try:
        documents = doc_loader.get_all_documents()
        return {
            "success": True,
            "count": len(documents),
            "documents": [
                {
                    "filename": doc.name,
                    "path": str(doc),
                    "type": doc.suffix[1:],
                    "size_bytes": doc.stat().st_size
                }
                for doc in documents
            ],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )

@app.post("/api/load-documents")
async def load_documents():
    """
    Endpoint untuk memuat dan mengekstrak teks dari semua dokumen di folder data
    """
    try:
        results = doc_loader.load_all_documents()
        
        # Hitung statistik
        successful = [r for r in results if r.get('success', False)]
        failed = [r for r in results if not r.get('success', False)]
        
        return {
            "success": True,
            "total_documents": len(results),
            "successful": len(successful),
            "failed": len(failed),
            "documents": results,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error loading documents: {str(e)}"
        )

@app.post("/api/index-documents")
async def index_documents():
    """
    Endpoint untuk memuat dokumen dan mengindeksnya ke vector store untuk RAG
    """
    try:
        # Load all documents
        results = doc_loader.load_all_documents()
        
        # Filter successful documents
        successful_docs = [r for r in results if r.get('success', False)]
        
        if not successful_docs:
            raise HTTPException(
                status_code=400,
                detail="No documents loaded successfully"
            )
        
        # Prepare texts and metadata for indexing
        all_chunks = []
        all_metadata = []
        
        for doc in successful_docs:
            # Chunk the document text
            chunks = doc_loader.chunk_text(doc['text'], chunk_size=1000, chunk_overlap=200)
            
            # Create metadata for each chunk
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "filename": doc['filename'],
                    "type": doc['type'],
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                })
        
        # Add to vector store
        index_result = rag_system.add_documents(all_chunks, metadatas=all_metadata)
        
        return {
            "success": True,
            "documents_processed": len(successful_docs),
            "chunks_indexed": len(all_chunks),
            "index_result": index_result,
            "timestamp": datetime.now().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error indexing documents: {str(e)}"
        )

@app.post("/api/query")
async def query_documents(request: QueryRequest):
    """
    Endpoint untuk query dokumen menggunakan RAG
    
    Parameters:
    - query: Pertanyaan atau query
    - top_k: Jumlah hasil yang ingin dikembalikan (default: 3)
    """
    try:
        result = rag_system.query(request.query, top_k=request.top_k)
        
        if not result['success']:
            raise HTTPException(
                status_code=500,
                detail=result.get('error', 'Query failed')
            )
        
        return {
            "success": True,
            "query": request.query,
            "results": result['results'],
            "count": result['count'],
            "timestamp": datetime.now().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error querying documents: {str(e)}"
        )

@app.post("/api/chat-with-context")
async def chat_with_context(request: ChatWithContextRequest):
    try:
        context = rag_system.get_context_for_query(request.message, top_k=request.top_k)
        
        template_vars = {
            "context": context,
            **(request.template_vars or {})
        }
        
        # Format patient data if provided
        if request.patient_data:
            formatted_patient_data = format_patient_data_for_prompt(request.patient_data)
            template_vars['patient_data'] = formatted_patient_data
        
        # Format prompt menggunakan template
        formatted = prompt_manager.format_prompt(
            template_name=request.template_name or "clinical_pathway",
            message=request.message,
            **template_vars
        )
        
        # Build messages with system prompt
        messages = [
            {
                'role': 'system',
                'content': formatted['system_prompt'],
            },
            {
                'role': 'user',
                'content': formatted['user_prompt'],
            }
        ]
        
        # Send to LLM
        response = ollama.chat(
            model=request.model,
            messages=messages,
            stream=False
        )
        
        response_content = response['message']['content']
        
        if request.clean_response:
            response_content = response_content.replace('\\n', '\n')
            response_content = response_content.replace('\\t', '\t')
        
        return {
            "success": True,
            "model": request.model,
            "template_used": formatted['template_name'],
            "message": request.message,
            "context_used": bool(context),
            "response": response_content,
            "response_format": formatted.get('response_format'),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error in chat with context: {str(e)}"
        )

@app.get("/api/rag-stats")
async def get_rag_stats():
    """
    Endpoint untuk melihat statistik RAG system
    """
    try:
        stats = rag_system.get_stats()
        return {
            "success": True,
            "stats": stats,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting RAG stats: {str(e)}"
        )

@app.get("/api/templates")
async def list_prompt_templates():
    """
    Endpoint untuk melihat daftar prompt templates yang tersedia
    """
    try:
        templates = prompt_manager.list_templates()
        return {
            "success": True,
            "count": len(templates),
            "templates": templates,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing templates: {str(e)}"
        )