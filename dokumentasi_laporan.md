# Dokumentasi Pembuatan Sistem Clinical Pathway API

## 📋 Ringkasan Proyek

**Nama Proyek**: Clinical Pathway API  
**Teknologi Utama**: FastAPI, Ollama (LLM), ChromaDB (Vector Database), LangChain  
**Tujuan**: Membangun sistem API untuk Clinical Pathway yang menggunakan RAG (Retrieval-Augmented Generation) untuk memberikan informasi medis berdasarkan dokumen rujukan.

---

## 🏗️ Arsitektur Sistem

```mermaid
graph TB
    A[Client/User] -->|HTTP Request| B[FastAPI Server]
    B -->|Query| C[RAG System]
    C -->|Retrieve Context| D[ChromaDB Vector Store]
    C -->|Generate Embedding| E[Ollama Embedding Model]
    B -->|Chat Request| F[Ollama LLM]
    F -->|Response| B
    B -->|HTTP Response| A
    G[Document Loader] -->|Load & Index| D
    H[PDF/TXT Documents] -->|Process| G
    I[Prompt Templates] -->|Format| F
```

### Komponen Utama:
1. **FastAPI Server** - Backend API server
2. **Ollama** - Local LLM untuk chat dan embeddings
3. **ChromaDB** - Vector database untuk menyimpan embeddings dokumen
4. **LangChain** - Framework untuk document processing
5. **Document Loader** - Modul untuk memuat dan memproses dokumen
6. **RAG System** - Sistem retrieval-augmented generation
7. **Prompt Templates** - Template untuk formatting prompt LLM

---

## 📝 Langkah-Langkah Implementasi

### **1. Persiapan Environment**

#### 1.1 Install Python 3.12.8
- Download Python 3.12.8 dari [python.org](https://www.python.org/downloads/)
- Install dengan mencentang "Add Python to PATH"
- Verifikasi instalasi: `python --version`

> [!IMPORTANT]
> Gunakan Python 3.12.8 (bukan 3.14) karena kompatibilitas dengan dependencies seperti `chromadb` dan `unstructured`.

#### 1.2 Setup Virtual Environment
```powershell
# Buat virtual environment
py -3.12 -m venv venv

# Aktifkan virtual environment
.\venv\Scripts\Activate.ps1

# Upgrade pip
pip install --upgrade pip
```

#### 1.3 Install Dependencies
```powershell
pip install -r requirements.txt
```

**Dependencies yang digunakan:**
- `fastapi==0.115.6` - Web framework
- `uvicorn[standard]==0.34.0` - ASGI server
- `ollama==0.4.7` - Ollama Python client
- `chromadb==0.5.23` - Vector database
- `langchain==0.3.15` - Document processing framework
- `langchain-community==0.3.15` - LangChain community tools
- `pypdf==5.1.0` - PDF processing
- `unstructured==0.18.27` - Document parsing
- `python-multipart==0.0.20` - File upload support

> [!WARNING]
> Instalasi `chromadb` memerlukan **Microsoft C++ Build Tools**. Download dari [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) dan pilih "Desktop development with C++".

---

### **2. Setup Ollama**

#### 2.1 Install Ollama
- Download Ollama dari [ollama.ai](https://ollama.ai)
- Install dan jalankan Ollama

#### 2.2 Download Model yang Diperlukan
```bash
# Download LLM model untuk chat
ollama pull gemma3:4b

# Download embedding model untuk RAG
ollama pull embeddinggemma:latest
```

#### 2.3 Verifikasi Model
```bash
ollama list
```

---

### **3. Struktur Proyek**

```
clinical-pathway-main/
├── main.py                 # FastAPI application utama
├── requirements.txt        # Python dependencies
├── SETUP.md               # Setup instructions
├── data/                  # Folder untuk dokumen (PDF, TXT, MD)
│   └── Ringkasan Kriteria Rujukan Pasien.pdf
├── loaders/               # Modul custom
│   ├── __init__.py
│   ├── document_loader.py    # Document loading & processing
│   ├── rag_system.py         # RAG implementation
│   └── prompt_templates.py   # Prompt template management
├── chroma_db/             # ChromaDB persistence (auto-generated)
└── venv/                  # Virtual environment
```

---

### **4. Implementasi Backend**

#### 4.1 Document Loader Module ([document_loader.py](file:///e:/clinical-pathway-main/loaders/document_loader.py))

**Fungsi Utama:**
- Memuat dokumen dari berbagai format (PDF, TXT, MD)
- Ekstraksi teks dari dokumen
- Text chunking untuk indexing

**Fitur:**
```python
class DocumentLoader:
    - get_all_documents()      # List semua dokumen
    - load_pdf()               # Load PDF file
    - load_text_file()         # Load TXT/MD file
    - load_document()          # Load berdasarkan tipe
    - load_all_documents()     # Load semua dokumen
    - chunk_text()             # Split text menjadi chunks
```

**Teknologi:**
- `PyPDFLoader` dari LangChain untuk PDF
- `RecursiveCharacterTextSplitter` untuk chunking

#### 4.2 RAG System Module ([rag_system.py](file:///e:/clinical-pathway-main/loaders/rag_system.py))

**Fungsi Utama:**
- Generate embeddings menggunakan Ollama
- Menyimpan dan query vector database
- Retrieval context untuk LLM

**Fitur:**
```python
class RAGSystem:
    - generate_embedding()        # Generate embedding dari text
    - add_documents()             # Tambah dokumen ke vector store
    - query()                     # Query dokumen relevan
    - get_context_for_query()     # Get formatted context
    - clear_collection()          # Clear vector store
    - get_stats()                 # Statistik vector store
```

**Teknologi:**
- ChromaDB untuk vector storage
- Ollama embeddings (`embeddinggemma:latest`)

#### 4.3 Prompt Templates Module ([prompt_templates.py](file:///e:/clinical-pathway-main/loaders/prompt_templates.py))

**Fungsi Utama:**
- Manajemen prompt templates untuk berbagai use case
- Format prompt dengan variabel dinamis

**Templates yang Tersedia:**
1. **default** - Chat biasa
2. **clinical_diagnosis** - Diagnosis klinis
3. **clinical_pathway** - Clinical pathway dengan RAG
4. **medical_summary** - Ringkasan medis
5. **treatment_plan** - Rencana perawatan

**Fitur:**
```python
class PromptTemplateManager:
    - get_template()      # Get template by name
    - list_templates()    # List semua templates
    - add_template()      # Tambah template baru
    - format_prompt()     # Format prompt dengan variables
```

#### 4.4 Main API Application ([main.py](file:///e:/clinical-pathway-main/main.py))

**Endpoint yang Diimplementasikan:**

| Kategori | Endpoint | Method | Fungsi |
|----------|----------|--------|--------|
| **Basic** | `/` | GET | Root endpoint |
| | `/health` | GET | Health check |
| | `/test` | GET | Test endpoint |
| **LLM** | `/api/chat` | POST | Chat dengan LLM |
| | `/api/models` | GET | List model Ollama |
| | `/api/templates` | GET | List prompt templates |
| **Documents** | `/api/documents` | GET | List dokumen |
| | `/api/load-documents` | POST | Load & extract dokumen |
| | `/api/index-documents` | POST | Index dokumen ke vector store |
| **RAG** | `/api/query` | POST | Query dokumen (tanpa LLM) |
| | `/api/chat-with-context` | POST | Chat dengan context (RAG) |
| | `/api/rag-stats` | GET | Statistik RAG system |

---

### **5. Alur Kerja Sistem**

#### 5.1 Document Indexing Flow
```mermaid
sequenceDiagram
    participant Client
    participant API
    participant DocLoader
    participant RAG
    participant ChromaDB
    participant Ollama

    Client->>API: POST /api/index-documents
    API->>DocLoader: load_all_documents()
    DocLoader->>DocLoader: Extract text from PDFs
    DocLoader->>DocLoader: Chunk text
    DocLoader-->>API: Return chunks + metadata
    API->>RAG: add_documents(chunks)
    loop For each chunk
        RAG->>Ollama: generate_embedding(chunk)
        Ollama-->>RAG: embedding vector
    end
    RAG->>ChromaDB: Store embeddings + text
    ChromaDB-->>RAG: Success
    RAG-->>API: Index result
    API-->>Client: Success response
```

#### 5.2 RAG Query Flow
```mermaid
sequenceDiagram
    participant Client
    participant API
    participant RAG
    participant ChromaDB
    participant Ollama
    participant LLM

    Client->>API: POST /api/chat-with-context
    API->>RAG: get_context_for_query(message)
    RAG->>Ollama: generate_embedding(query)
    Ollama-->>RAG: query embedding
    RAG->>ChromaDB: query(embedding, top_k=3)
    ChromaDB-->>RAG: relevant chunks
    RAG-->>API: formatted context
    API->>API: format_prompt(template, context)
    API->>LLM: chat(messages)
    LLM-->>API: response
    API-->>Client: Final response with context
```

---

### **6. Cara Menjalankan Aplikasi**

#### 6.1 Persiapan
```powershell
# 1. Aktifkan virtual environment
.\venv\Scripts\Activate.ps1

# 2. Pastikan Ollama running
# (Buka Ollama app atau jalankan di background)

# 3. Siapkan dokumen di folder data/
# Letakkan file PDF/TXT di folder data/
```

#### 6.2 Jalankan Server
```powershell
# Development mode (auto-reload)
uvicorn main:app --reload

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000
```

Server akan berjalan di: `http://localhost:8000`

#### 6.3 Testing API

**Akses Dokumentasi Interaktif:**
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

**Contoh Request dengan cURL:**

```bash
# 1. Health Check
curl http://localhost:8000/health

# 2. List Documents
curl http://localhost:8000/api/documents

# 3. Index Documents
curl -X POST http://localhost:8000/api/index-documents

# 4. Chat dengan LLM
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Apa itu clinical pathway?",
    "model": "gemma3:4b"
  }'

# 5. Chat dengan Context (RAG)
curl -X POST http://localhost:8000/api/chat-with-context \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Apa kriteria rujukan pasien?",
    "model": "gemma3:4b",
    "top_k": 3
  }'
```

---

### **7. Fitur-Fitur Utama**

#### 7.1 RAG (Retrieval-Augmented Generation)
- **Tujuan**: Memberikan jawaban LLM yang akurat berdasarkan dokumen rujukan
- **Cara Kerja**:
  1. Dokumen di-chunk menjadi bagian kecil
  2. Setiap chunk diubah menjadi embedding vector
  3. Saat query, sistem mencari chunk paling relevan
  4. Chunk relevan dijadikan context untuk LLM
  5. LLM menjawab berdasarkan context

#### 7.2 Prompt Templates
- **Tujuan**: Standardisasi format prompt untuk berbagai use case
- **Manfaat**:
  - Konsistensi output
  - Mudah di-maintain
  - Reusable untuk berbagai skenario

#### 7.3 Document Processing
- **Format Supported**: PDF, TXT, MD
- **Fitur**:
  - Auto-detection file type
  - Text extraction
  - Intelligent chunking dengan overlap

---

### **8. Teknologi & Alasan Pemilihan**

| Teknologi | Alasan Pemilihan |
|-----------|------------------|
| **FastAPI** | Modern, cepat, auto-documentation, type hints |
| **Ollama** | Local LLM, privacy, no API cost, customizable |
| **ChromaDB** | Lightweight vector DB, easy setup, Python-native |
| **LangChain** | Rich ecosystem untuk document processing |
| **Python 3.12** | Stable, compatible dengan semua dependencies |

---

### **9. Challenges & Solutions**

#### Challenge 1: Python Version Compatibility
- **Problem**: Python 3.14 tidak kompatibel dengan `unstructured` dan `onnxruntime`
- **Solution**: Downgrade ke Python 3.12.8

#### Challenge 2: ChromaDB Build Error
- **Problem**: `chroma-hnswlib` memerlukan C++ compiler
- **Solution**: Install Microsoft C++ Build Tools

#### Challenge 3: Embedding Performance
- **Problem**: Generate embedding untuk banyak dokumen lambat
- **Solution**: Batch processing dan caching

---

### **10. Testing & Validation**

#### 10.1 Unit Testing
- Test document loader dengan berbagai format
- Test RAG query dengan sample data
- Test prompt template formatting

#### 10.2 Integration Testing
- Test end-to-end flow: upload → index → query
- Test API endpoints dengan Swagger UI
- Test dengan real medical documents

#### 10.3 Performance Testing
- Measure embedding generation time
- Measure query response time
- Test dengan berbagai ukuran dokumen

---

### **11. Future Improvements**

1. **Authentication & Authorization**
   - Implement JWT tokens
   - Role-based access control

2. **Database Integration**
   - PostgreSQL untuk metadata
   - Redis untuk caching

3. **Advanced RAG**
   - Hybrid search (keyword + semantic)
   - Re-ranking results
   - Multi-query retrieval

4. **UI Development**
   - Web interface untuk chat
   - Document upload interface
   - Analytics dashboard

5. **Deployment**
   - Docker containerization
   - CI/CD pipeline
   - Cloud deployment (AWS/GCP/Azure)

---

## 📚 Referensi

1. **FastAPI Documentation**: https://fastapi.tiangolo.com/
2. **Ollama Documentation**: https://ollama.ai/docs
3. **ChromaDB Documentation**: https://docs.trychroma.com/
4. **LangChain Documentation**: https://python.langchain.com/
5. **RAG Concepts**: https://www.pinecone.io/learn/retrieval-augmented-generation/

---

## 🎯 Kesimpulan

Sistem Clinical Pathway API berhasil diimplementasikan dengan fitur:
- ✅ REST API menggunakan FastAPI
- ✅ Local LLM integration dengan Ollama
- ✅ RAG system untuk context-aware responses
- ✅ Document processing (PDF, TXT, MD)
- ✅ Vector database dengan ChromaDB
- ✅ Flexible prompt templates
- ✅ Interactive API documentation

Sistem ini dapat digunakan sebagai foundation untuk aplikasi clinical pathway yang lebih kompleks dengan penambahan fitur authentication, database, dan user interface.
