# NEXA-VA

NEXA is a voice-based personal assistant built using Python, FastAPI and JavaScript. The idea behind this project was to go beyond a regular chatbot and build an assistant that can understand a request, decide how to handle it, and perform basic tasks on a computer.

The application runs locally in the browser. It uses Groq for language and vision models, Tavily for web search, and FAISS for retrieving relevant context from previous conversations and local notes.

## Features

- Voice and text input with streamed responses and text-to-speech.
- General chat, live web search and automatic intent routing.
- Conversation history and context retrieval using a local vector store.
- Opening websites and supported desktop applications.
- Excel workbook operations, including reading ranges, updating cells and adding rows.
- Camera/image analysis and image generation through external APIs.

## How it works

1. The frontend sends the user's text or voice input to the FastAPI backend.
2. In NEXA mode, the intent classifier identifies whether the request needs a conversation response, web search or a supported task.
3. The appropriate service handles the request. For conversation responses, relevant context can be retrieved from the FAISS index and passed to the language model.
4. The backend streams the response to the frontend. Text-to-speech can play the response as it arrives.

Web search and image analysis require access to their respective external services. Desktop and Excel integration are primarily intended for Windows.

## Tech stack

| Area | Tools |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript, WebGL |
| Language models | Groq, LangChain |
| Memory | FAISS, Sentence Transformers |
| Web search | Tavily |
| Speech | Browser Speech Recognition, edge-tts |
| Desktop and Excel | pywin32, openpyxl |

## Project structure

```text
NEXA-VA/
├── app/
│   ├── main.py              # API routes and streaming
│   ├── models.py            # Request and response models
│   ├── services/            # Chat, intent routing, memory and tasks
│   └── utils/               # Shared utility functions
├── frontend/                # Browser interface and audio assets
├── config.py                # Environment variables and settings
├── run.py                   # Application entry point
├── requirements.txt
├── .env.example
└── .gitignore
```

The `database/` directory is created when the application runs. It stores local learning notes, chat history, camera captures, Excel files and the vector index. These files are not included in the repository.

## Running locally

Use Python 3.10 or newer on Windows. A Groq API key is required for model responses, and a Tavily API key is optional for web search.

Clone the repository and install the dependencies:

```bash
git clone https://github.com/SujalSakla/NEXA-VA.git
cd NEXA-VA
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your API keys:

```env
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
```

Start the server:

```bash
python run.py
```

Open http://localhost:8000 in a browser that supports speech recognition.

Use `GET /health` to check the backend status. If chat fails, check the API key and model availability. If web search fails, check the Tavily key.

Do not commit your `.env` file or personal runtime data. Run the application on a trusted network only; the development server listens on all network interfaces and enabled features can send prompts, images or search queries to external services.

## Project credits

Developed as a collaborative project by Sujal Sakla and Manas Doye. Repository maintained by Sujal Sakla.
