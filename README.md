# Simple PDF & Website Chatbot

A simple RAG chatbot built with **LangChain**, **LangGraph**, **Gemini**, and **Streamlit**. Upload a PDF or enter a website URL and chat with its content.

## How It Works

```text
PDF or Website → Read Text → Split into Chunks → Save Embeddings (Memory)
                                                          ↓
User Question → [LangGraph: retrieve] → [LangGraph: generate] → Answer
```

- **LangChain** handles document loading (`Document`), chunking (`RecursiveCharacterTextSplitter`), embeddings (`GoogleGenerativeAIEmbeddings`), vector search (`InMemoryVectorStore`), and Gemini LLM calls (`ChatGoogleGenerativeAI`).
- **LangGraph** connects the steps into a stateful workflow (`START → retrieve → generate → END`) with `MemorySaver` to remember chat history.
- **Streamlit** provides the web UI in a single easy-to-read file: `app.py`.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your Gemini API key:**
   Copy `.env.example` to `.env` and add your key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
   *(You can also use `GEMINI_API_KEY` instead of `GOOGLE_API_KEY`.)*

3. **Run the app:**
   ```bash
   python -m streamlit run app.py
   ```

## Features

- Upload a PDF and ask questions about it
- Enter a website URL and chat with its content
- Combine multiple PDFs and websites in one session
- Multi-turn conversation memory via LangGraph `MemorySaver`
- **Clear All** button to reset sources and chat history

## Security Note

`.env` is listed in `.gitignore` so your API key is never committed or pushed to GitHub.
