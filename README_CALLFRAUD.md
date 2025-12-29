# CallFraud - Flask + RAG demo

This project is a minimal starter for building a fraud-call detector using:
- Flask for API endpoints
- OpenAI for transcription and LLM
- LangChain + FAISS for a simple RAG setup

Files created:
- `callfraud/app.py`: Flask app with `/ingest`, `/analyze` and `/query` endpoints
- `callfraud/rag/*`: simple vector store and RAG agent
- `callfraud/utils/transcribe.py`: OpenAI Whisper transcription helper
- `callfraud/.env.example`: sample env file

Quick start

1. Create and activate a Python virtualenv (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r callfraud/requirements.txt
```

3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

4. Run the app:

```powershell
python callfraud/app.py
```

Use `/ingest` to index known fraud scripts (JSON: { "texts": ["text1", "text2"] }).
Send an audio file to `/analyze` (multipart form field `audio`) to get a transcription and a short fraud analysis.

Notes & next steps
- This is a starting scaffold. You will want to add persistent vectorstore persistence, better text-splitting, streaming or call-bridge integration for live calls, and robust error handling.
