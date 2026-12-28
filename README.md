# NEXA-VA

A personal voice assistant built with Python, FastAPI and JavaScript. NEXA can answer questions, search the web and carry out certain desktop tasks from a browser interface.

## What NEXA can do

- Accept typed or spoken requests and read responses aloud.
- Choose between general chat, web search and supported tasks.
- Use previous chats and local notes as context.
- Open websites and desktop applications, and work with Excel files.
- Analyse camera images and generate images using external services.

## Backend

The browser converts speech to text using the Speech Recognition API. FastAPI receives the message and passes it to the backend services:

| Module | Role |
|---|---|
| `brain_service.py` | Classify the request |
| `chat_service.py` | Manage conversations and route requests |
| `groq_service.py` | Generate chat responses |
| `realtime_service.py` | Search the web with Tavily |
| `vector_store.py` | Retrieve relevant memory with FAISS and sentence embeddings |
| `task_executor.py` | Handle supported desktop tasks |
| `excel_service.py` | Read and update Excel workbooks |
| `vision_service.py` | Send image requests to the vision model |

The response is streamed back to the frontend, with optional speech output through edge-tts.

## Setup

Use Python 3.10+ on Windows. The desktop integration uses pywin32. Some features also depend on internet access and API availability.

```bash
git clone https://github.com/SujalSakla/NEXA-VA.git
cd NEXA-VA
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Groq API key. Tavily is optional if you do not need web search.

```env
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
```

```bash
python run.py
```

Open http://localhost:8000 in a browser with microphone and speech recognition support. The backend status is available at http://localhost:8000/health.

## Files

```text
app/          FastAPI routes, services and utilities
frontend/     HTML, CSS, JavaScript and audio
config.py     Application settings
run.py        Server entry point
```

The `database/` folder is generated at runtime and stores local notes, chat history, camera captures, workbooks and the vector index. It is ignored by Git along with the real `.env` file.

## Notes

This is a local development project, not a hosted multi-user service. The server binds to all network interfaces; keep it on a trusted network. Enabled external services may receive prompts, images or search queries.

Developed by Sujal Sakla and Manas Doye. Repository maintained by Sujal Sakla.
