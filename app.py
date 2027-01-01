"""Minimal Streamlit UI for the document tutor. Run: streamlit run app.py"""
import hashlib
import html
import os
import re

import pypdfium2 as pdfium
import streamlit as st

from rag import STYLES, build_index, load_embeddings, overview, read_file, retrieve, stream_answer

st.set_page_config(page_title="DocTutor", page_icon="✨", layout="wide", initial_sidebar_state="expanded")

def avatar(start, end, drawing):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        f'<defs><linearGradient id="g" x2="1" y2="1"><stop stop-color="{start}"/>'
        f'<stop offset="1" stop-color="{end}"/></linearGradient></defs>'
        f'<circle cx="32" cy="32" r="32" fill="url(#g)"/>{drawing}</svg>'
    )


AVATARS = {
    # Student: graduation cap
    "user": avatar("#f59e0b", "#ec4899",
        '<path d="M32 17 54 27 32 37 10 27Z" fill="#fff"/>'
        '<path d="M20 34v9c6 6 18 6 24 0v-9l-12 6Z" fill="#fff"/>'
        '<path d="M52 28v13" stroke="#fff" stroke-width="3" stroke-linecap="round"/>'
        '<circle cx="52" cy="43" r="3" fill="#fff"/>'),
    # Bot: friendly robot face
    "assistant": avatar("#6366f1", "#a855f7",
        '<path d="M32 13v8" stroke="#fff" stroke-width="3"/><circle cx="32" cy="13" r="4" fill="#fff"/>'
        '<rect x="14" y="21" width="36" height="28" rx="11" fill="#fff"/>'
        '<circle cx="24" cy="33" r="4" fill="#4f46e5"/><circle cx="40" cy="33" r="4" fill="#4f46e5"/>'
        '<path d="M25 41q7 5 14 0" fill="none" stroke="#4f46e5" stroke-width="3" stroke-linecap="round"/>'),
}

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stDecoration"] {display: none;}
.block-container {max-width: 1300px; padding-top: 3rem;}
.hero {text-align: center; margin-bottom: 1.2rem;}
.hero h1 {
    font-size: 2.4rem; font-weight: 800; letter-spacing: -0.04em; margin: 0; padding: 0;
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p {opacity: .6; margin-top: .5rem;}
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #a855f7; border-radius: 18px; background: rgba(168,85,247,.06);
}
[data-testid="stChatMessage"] {border-radius: 18px; padding: 1rem;}
.stButton button {border-radius: 999px; border: 1px solid rgba(168,85,247,.4);}
.stButton button:hover {border-color: #a855f7; color: #a855f7;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(168,85,247,.2);}
.brand {font-weight: 800; font-size: 1.25rem; margin-bottom: .5rem;}
.doc {
    display: flex; gap: .7rem; align-items: center; padding: .6rem .7rem; margin-bottom: .5rem;
    border: 1px solid rgba(168,85,247,.25); border-radius: 14px; background: rgba(168,85,247,.07);
}
.badge {
    flex: none; width: 2.6rem; padding: .45rem 0; border-radius: 9px; text-align: center;
    font-size: .68rem; font-weight: 700; color: #fff; background: linear-gradient(135deg, #6366f1, #ec4899);
}
.info {min-width: 0;}
.name {font-size: .87rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.meta {font-size: .74rem; opacity: .6;}
.stButton button {min-height: 3rem; transition: transform .15s, box-shadow .15s;}
.stButton button:hover {transform: translateY(-2px); box-shadow: 0 6px 18px rgba(168,85,247,.25);}
[data-testid="stChatMessage"] > img {width: 2.6rem; height: 2.6rem; border-radius: 50%; box-shadow: 0 3px 10px rgba(99,102,241,.35);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Warming up...")
def embeddings():
    return load_embeddings()


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        key = None
    return key or os.getenv("GROQ_API_KEY")


@st.cache_data(max_entries=20, show_spinner=False)
def page_count(data):
    return len(pdfium.PdfDocument(data))


@st.cache_data(max_entries=50, show_spinner=False)
def page_image(data, number):
    return pdfium.PdfDocument(data)[number - 1].render(scale=1.6).to_pil()


def show_document(files):
    names = [name for name, _ in files]
    index = st.selectbox(
        "Document", range(len(names)), format_func=lambda i: names[i], label_visibility="collapsed",
    )
    name, data = files[index]
    try:
        if name.lower().endswith(".pdf"):
            total = page_count(data)
            number = 1
            if total > 1:
                number = st.number_input(f"Page (of {total})", 1, total, key=f"page-{index}-{name}")
            with st.container(height=520):
                st.image(page_image(data, number), use_container_width=True)
        else:
            text = "\n\n".join(d.page_content for d in read_file(name, data))
            with st.container(height=520):
                st.text(text or "No text found in this file.")
    except Exception:
        st.warning("Can't preview this file.")


state = st.session_state
state.setdefault("messages", [])
state.setdefault("store", None)
state.setdefault("file_id", None)
state.setdefault("skipped", [])

st.markdown(
    '<div class="hero"><h1>DocTutor</h1><p>Your notes, explained. Ask anything.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="brand">✨ DocTutor</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Add documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True,
    )
    documents = st.container()
    st.divider()
    style = st.radio("Answer style", list(STYLES))
    api_key = get_api_key() or st.text_input("Groq API key", type="password")
    if st.button("Clear chat", use_container_width=True):
        state.messages = []
        st.rerun()

files = [(f.name, f.getvalue()) for f in uploads or []]
file_id = tuple((name, hashlib.md5(data).hexdigest()) for name, data in files)

# Rebuild the index only when the uploaded files change.
if file_id != state.file_id:
    state.store, state.skipped, state.messages = None, [], []
    if files:
        with st.spinner("Reading your files..."):
            state.store, _, state.skipped = build_index(files, embeddings())
    state.file_id = file_id

with documents:
    if files:
        st.caption(f"YOUR DOCUMENTS ({len(files)})")
    for name, data in files:
        kind = name.rsplit(".", 1)[-1].upper()
        size = f"{len(data) / 1024 / 1024:.1f} MB" if len(data) >= 1024 * 1024 else f"{max(1, round(len(data) / 1024))} KB"
        status = "Couldn't read" if name in state.skipped else "Ready"
        safe = html.escape(name)
        st.markdown(
            f'<div class="doc"><div class="badge">{kind}</div><div class="info">'
            f'<div class="name" title="{safe}">{safe}</div>'
            f'<div class="meta">{size} · {status}</div></div></div>',
            unsafe_allow_html=True,
        )

if state.skipped:
    st.warning("Couldn't read: " + ", ".join(state.skipped))

if state.store is None:
    st.info("👈 Add a PDF, Word or text file in the sidebar to start.")
    st.stop()

doc_column, chat_column = st.columns([1, 1], gap="large")

with doc_column:
    st.markdown("##### 📄 Document")
    show_document(files)

with chat_column:
    st.markdown("##### 💬 Chat")
    chat = st.container(height=520)
    typed = st.chat_input("Ask about your document...")

suggestion = None
with chat:
    for message in state.messages:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])
    if not state.messages:
        st.caption("Try one of these, or type your own question.")
        prompts = {
            "📝 Summarise": "Summarise this document",
            "🎯 Key points": "What are the main points of this document?",
            "❓ Quiz me": "Give me an overview quiz on the whole document",
        }
        for label, prompt in prompts.items():
            if st.button(label, use_container_width=True):
                suggestion = prompt

question = typed or suggestion

if question:
    if not api_key:
        chat.info("Add your Groq API key in the sidebar.")
        st.stop()
    whole_file = re.search(r"summar|overview|main points|whole (document|file)", question, re.I)
    with chat:
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(question)
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            try:
                docs = overview(state.store) if whole_file else retrieve(state.store, question, state.messages)
                answer = st.write_stream(stream_answer(api_key, question, docs, state.messages, style))
            except Exception as error:
                st.error(f"Couldn't get an answer: {error}")
                st.stop()
    state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    st.rerun()
