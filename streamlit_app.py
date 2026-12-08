"""Streamlit chat UI.  Run: streamlit run streamlit_app.py"""
import hashlib
import os
from pathlib import Path

import streamlit as st

import rag

MAX_QUESTIONS = 20          # per browser session, to protect the owner's API quota
EXAMPLES = ["Give an overall summary",
            "Was Manchester City found guilty of the charges?",
            "What was the Mancini Arrangement?",
            "What standard of proof was applied?"]

st.set_page_config(page_title="Ask the MCFC Decision", page_icon="⚖️")

try:                        # Streamlit Cloud keeps keys in st.secrets; locally rag.py reads .env
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "GROQ_MODEL", "GEMINI_MODEL", "PDF_URL"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except FileNotFoundError:
    pass


# Streamlit reloads changed code but keeps cached objects, so key the cache on rag.py itself: otherwise
# an old Retriever is called by new code after a deploy. max_entries frees the old models.
RAG_VERSION = hashlib.sha256(Path(rag.__file__).read_bytes()).hexdigest()


@st.cache_resource(show_spinner="Getting the search ready...", max_entries=1)
def load_retriever(version):
    if not (rag.INDEX_DIR / "chunks.json").exists():
        rag.ingest()
    return rag.Retriever()


class NotCached(Exception):
    """Carries a fallback reply out of the cached function, so a temporary failure is not remembered."""


@st.cache_data(show_spinner=False, max_entries=500, ttl=24 * 3600)
def cached_answer(key, version, _question):
    # underscore arguments are not part of the cache key; models load only when a new answer is needed
    reply = rag.answer(_question, load_retriever(version))
    if reply[0].startswith(rag.FALLBACK_START):
        raise NotCached(reply)
    return reply


def answer(question):
    """Same question from any visitor is answered once, which saves the shared API quota."""
    key = " ".join(question.lower().split()).rstrip(" ?.!")
    try:
        return cached_answer(key, RAG_VERSION, question)
    except NotCached as e:
        return e.args[0]


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"].replace("$", "\\$"))
        if message.get("sources"):
            with st.expander(f"Sources ({len(message['sources'])})"):
                for i, h in enumerate(message["sources"], 1):
                    para = f", para {h['para']}" if h["para"] else ""
                    st.markdown(f"**[{i}] page {h['page']}{para}**")
                    st.text(h["text"])


st.title("Ask the MCFC Decision")
st.caption("Unofficial project over the Independent Commission decision (Premier League v Manchester City). "
           "Press reports say the Club has appealed and sanctions are still to be decided. "
           f"AI answers can be wrong: check the cited pages in the [published PDF]({rag.PDF_URL}).")

history = st.session_state.setdefault("history", [])
for message in history:
    show(message)

picked = None
if not history:
    for example in EXAMPLES:
        if st.button(example):
            picked = example
question = (st.chat_input("Ask a question about the decision", max_chars=500) or picked or "").strip()

if question:
    if sum(m["role"] == "user" for m in history) >= MAX_QUESTIONS:
        st.warning("Question limit reached for this session.")
        st.stop()
    history.append({"role": "user", "text": question})
    show(history[-1])
    with st.spinner("Searching the decision..."):
        text, hits = answer(question)
    history.append({"role": "assistant", "text": text, "sources": hits})
    show(history[-1])

load_retriever(RAG_VERSION)  # warm up last, so the page is visible while models load
