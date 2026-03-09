# Clinical Pathway API - Setup Guide

## Virtual Environment Setup ✅

Virtual environment telah berhasil dibuat dan semua package telah diinstall!

### Package yang Terinstall:

#### Core Framework
- ✅ FastAPI 0.115.5
- ✅ Uvicorn 0.32.1 (dengan standard extras)

#### LLM & RAG System
- ✅ Ollama 0.4.4
- ✅ ChromaDB 1.4.0

#### Document Processing
- ✅ PyPDF2 3.0.1

## Cara Menggunakan

### 1. Aktivasi Virtual Environment

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Bash (Git Bash/WSL):**
```bash
source venv/Scripts/activate
```

### 2. Menjalankan Aplikasi

Setelah virtual environment aktif, jalankan:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Atau gunakan script yang sudah disediakan:**

**Windows:**
```cmd
run.bat
```

**Bash:**
```bash
./run.sh
```

### 3. Akses API

Setelah aplikasi berjalan, Anda dapat mengakses:

- **API Documentation (Swagger UI):** http://localhost:8000/docs
- **Alternative API Documentation (ReDoc):** http://localhost:8000/redoc
- **Root Endpoint:** http://localhost:8000/

## Endpoints yang Tersedia

### Basic Endpoints
- `GET /` - Root endpoint
- `GET /health` - Health check
- `GET /test` - Test endpoint

### LLM Endpoints
- `POST /api/chat` - Chat dengan LLM
- `GET /api/models` - List model Ollama yang tersedia
- `GET /api/templates` - List prompt templates

### Document & RAG Endpoints
- `GET /api/documents` - List dokumen di folder data
- `POST /api/load-documents` - Load dan ekstrak teks dari dokumen
- `POST /api/index-documents` - Index dokumen ke vector store
- `POST /api/query` - Query dokumen menggunakan RAG
- `POST /api/chat-with-context` - Chat dengan context dari dokumen
- `GET /api/rag-stats` - Statistik RAG system

## Catatan Penting

### Ollama
Pastikan Ollama sudah terinstall dan berjalan di sistem Anda. Download dari: https://ollama.ai

Model yang digunakan:
- `gemma3:4b` - Model LLM default
- `embeddinggemma:latest` - Model embedding untuk RAG

Pull model dengan:
```bash
ollama pull gemma3:4b
ollama pull embeddinggemma:latest
```

### Tesseract OCR (Opsional)
Jika ingin menggunakan OCR untuk gambar, install Tesseract:
- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- Tambahkan Tesseract ke PATH

## Troubleshooting

### Virtual Environment tidak aktif
Pastikan Anda menjalankan perintah aktivasi dari direktori proyek.

### Port 8000 sudah digunakan
Ubah port dengan menambahkan `--port 8001` (atau port lain) pada perintah uvicorn.

### Ollama tidak terhubung
Pastikan Ollama service berjalan dengan menjalankan `ollama serve` di terminal terpisah.

## Struktur Proyek

```
clinical_pathway/
├── venv/                  # Virtual environment
├── data/                  # Folder untuk dokumen PDF/DOCX/PPTX/XLSX
├── chroma_db/            # ChromaDB vector store
├── loaders/              # Document loaders dan RAG system
│   ├── document_loader.py
│   ├── rag_system.py
│   └── prompt_templates.py
├── main.py               # FastAPI application
├── requirements.txt      # Python dependencies
├── run.sh               # Bash run script
└── run.bat              # Windows run script
```

## Next Steps

1. ✅ Virtual environment sudah setup
2. ✅ Semua package sudah terinstall
3. 🔄 Install dan jalankan Ollama
4. 🔄 Pull model yang dibutuhkan
5. 🔄 Tambahkan dokumen ke folder `data/`
6. 🔄 Jalankan aplikasi dan test endpoints

Selamat coding! 🚀
