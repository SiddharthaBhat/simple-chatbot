import html
import io
import os
import re
from typing import Annotated

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pypdf import PdfReader
from typing_extensions import TypedDict

# ==========================================
# STEP 1: Load API Key from .env
# ==========================================
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"


# ==========================================
# STEP 2: Read text from PDF or Website
# ==========================================
def read_pdf(pdf_file) -> list[Document]:
    """Read every page of an uploaded PDF and return LangChain Documents."""
    reader = PdfReader(io.BytesIO(pdf_file.getvalue()))
    docs = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": f"{pdf_file.name} (page {page_num})"},
                )
            )
    if not docs:
        raise ValueError("No readable text found in this PDF.")
    return docs


def read_website(url: str) -> list[Document]:
    """Download a webpage and strip HTML tags to get clean text."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    response.raise_for_status()

    # Remove <script> and <style> blocks, then remove remaining HTML tags
    page_html = re.sub(r"<(script|style).*?>.*?</\1>", " ", response.text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", page_html)
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()

    if not text:
        raise ValueError("Could not extract text from this website.")
    return [Document(page_content=text, metadata={"source": url})]


# ==========================================
# STEP 3: Split text & save to Vector Store
# ==========================================
def add_to_vector_store(docs: list[Document], vector_store=None) -> InMemoryVectorStore:
    """Split documents into small chunks, embed them, and store them in memory."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    if vector_store is None:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL, google_api_key=API_KEY
        )
        vector_store = InMemoryVectorStore(embedding=embeddings)

    vector_store.add_documents(chunks)
    return vector_store


# ==========================================
# STEP 4: Build LangGraph (Retrieve -> Answer)
# ==========================================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # Full chat history
    context: str                                          # Matching text chunks


def get_reply_text(content) -> str:
    """Convert Gemini response content into a plain string."""
    if isinstance(content, str):
        return content
    return "\n".join(item.get("text", "") for item in content if isinstance(item, dict))


def build_graph(vector_store, memory):
    """Create a 2-step LangGraph workflow: retrieve -> generate."""
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL, google_api_key=API_KEY, temperature=0.2
    )

    # Node 1: Search the PDF/website for chunks relevant to the user's question
    def retrieve(state: ChatState):
        if vector_store is None:
            return {"context": ""}
        question = state["messages"][-1].content
        found_docs = vector_store.similarity_search(question, k=4)
        context = "\n\n".join(
            f"[{doc.metadata.get('source', 'source')}]\n{doc.page_content}"
            for doc in found_docs
        )
        return {"context": context}

    # Node 2: Ask Gemini to answer using that context + chat history
    def generate(state: ChatState):
        if state["context"]:
            prompt = (
                "Answer the question using only the context below. "
                "If the answer is not in the context, say you couldn't find it.\n\n"
                f"Context:\n{state['context']}"
            )
        else:
            prompt = "Tell the user to upload a PDF or add a website URL in the sidebar first."

        response = llm.invoke([SystemMessage(content=prompt), *state["messages"]])
        return {"messages": [response]}

    # Connect the graph: START -> retrieve -> generate -> END
    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile(checkpointer=memory)


# ==========================================
# STEP 5: Streamlit UI - Setup & Sidebar
# ==========================================
st.set_page_config(page_title="Simple PDF & Web Chatbot", page_icon="💬")
st.title("💬 PDF & Website Chatbot")

if not API_KEY:
    st.error("API key not found. Add GOOGLE_API_KEY (or GEMINI_API_KEY) to your .env file.")
    st.stop()

# Keep data across Streamlit reruns
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sources" not in st.session_state:
    st.session_state.sources = []

with st.sidebar:
    st.header("Add Knowledge")

    # Upload PDF
    pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button("Load PDF") and pdf_file:
        with st.spinner("Reading PDF..."):
            try:
                docs = read_pdf(pdf_file)
                st.session_state.vector_store = add_to_vector_store(
                    docs, st.session_state.vector_store
                )
                st.session_state.sources.append(pdf_file.name)
                st.success(f"Loaded {pdf_file.name}")
            except Exception as e:
                st.error(f"Error: {e}")

    # Enter Website URL
    url = st.text_input("Website URL", placeholder="https://example.com")
    if st.button("Load Website") and url:
        with st.spinner("Reading website..."):
            try:
                docs = read_website(url)
                st.session_state.vector_store = add_to_vector_store(
                    docs, st.session_state.vector_store
                )
                st.session_state.sources.append(url)
                st.success("Website loaded!")
            except Exception as e:
                st.error(f"Error: {e}")

    # Show loaded files/URLs
    if st.session_state.sources:
        st.divider()
        st.write("**Loaded:**")
        for s in st.session_state.sources:
            st.write(f"- {s}")

    st.divider()
    if st.button("Clear All"):
        st.session_state.vector_store = None
        st.session_state.memory = MemorySaver()
        st.session_state.messages = []
        st.session_state.sources = []
        st.rerun()


# ==========================================
# STEP 6: Streamlit UI - Chat Box
# ==========================================
# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Handle new question
if question := st.chat_input("Ask a question about your PDF or website..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                bot = build_graph(st.session_state.vector_store, st.session_state.memory)
                result = bot.invoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={"configurable": {"thread_id": "main-chat"}},
                )
                answer = get_reply_text(result["messages"][-1].content)
            except Exception as e:
                answer = f"Error: {e}"

            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
