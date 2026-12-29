import html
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

# 1. Load Gemini API key from .env
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


# 2. Extract text from a PDF or Website (returns LangChain Documents)
def read_pdf(pdf_file):
    pdf_file.seek(0)
    docs = []
    for i, page in enumerate(PdfReader(pdf_file).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": f"{pdf_file.name} (page {i})"}))
    return docs


def read_website(url):
    url = url.strip() if url.strip().startswith(("http://", "https://")) else "https://" + url.strip()
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()
    raw = re.sub(r"<(script|style).*?>.*?</\1>", " ", resp.text, flags=re.S | re.I)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()
    return [Document(page_content=text, metadata={"source": url})] if text else []


# 3. LangChain: Split text into chunks & store embeddings in memory
def save_docs(docs, store):
    if not docs:
        raise ValueError("No readable text found.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    if store is None:
        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=API_KEY)
        store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks)
    return store


# 4. LangGraph: 2-step workflow (retrieve -> generate) with memory
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context: str


def build_graph(store, memory):
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=API_KEY, temperature=0.2)

    def retrieve(state: ChatState):
        if store is None:
            return {"context": ""}
        docs = store.similarity_search(state["messages"][-1].content, k=4)
        context = "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)
        return {"context": context}

    def generate(state: ChatState):
        system = (
            f"Answer using only this context. If not found, say so.\n\n{state['context']}"
            if state["context"]
            else "Ask the user to upload a PDF or load a website URL first."
        )
        reply = llm.invoke([SystemMessage(content=system), *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=memory)


# 5. Streamlit UI
st.set_page_config(page_title="PDF & Web Chatbot", page_icon="💬")
st.title("💬 PDF & Website Chatbot")

if not API_KEY:
    st.error("Add GOOGLE_API_KEY (or GEMINI_API_KEY) to your .env file.")
    st.stop()

st.session_state.setdefault("store", None)
st.session_state.setdefault("memory", MemorySaver())
st.session_state.setdefault("messages", [])
st.session_state.setdefault("sources", [])

with st.sidebar:
    st.header("Add Source")

    pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button("Load PDF") and pdf:
        try:
            st.session_state.store = save_docs(read_pdf(pdf), st.session_state.store)
            st.session_state.sources.append(pdf.name)
            st.success(f"Loaded {pdf.name}")
        except Exception as e:
            st.error(f"Error: {e}")

    url = st.text_input("Website URL", placeholder="https://example.com")
    if st.button("Load Website") and url:
        try:
            st.session_state.store = save_docs(read_website(url), st.session_state.store)
            st.session_state.sources.append(url)
            st.success("Website loaded!")
        except Exception as e:
            st.error(f"Error: {e}")

    if st.session_state.sources:
        st.divider()
        st.write("**Loaded:**\n" + "\n".join(f"- {s}" for s in st.session_state.sources))

    st.divider()
    if st.button("Clear All"):
        st.session_state.update(store=None, memory=MemorySaver(), messages=[], sources=[])
        st.rerun()

# 6. Chat loop
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if question := st.chat_input("Ask about your PDF or website..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                bot = build_graph(st.session_state.store, st.session_state.memory)
                result = bot.invoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={"configurable": {"thread_id": "main"}},
                )
                content = result["messages"][-1].content
                answer = (
                    content
                    if isinstance(content, str)
                    else "\n".join(x["text"] for x in content if isinstance(x, dict) and "text" in x)
                )
            except Exception as e:
                answer = f"Error: {e}"
        st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
