import re
import streamlit as st

from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="Archive — Document Q&A", page_icon="📇", layout="wide")

with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# -----------------------------
# Session State
# -----------------------------

if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()

if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "doc_names" not in st.session_state:
    st.session_state.doc_names = []


QUALITY_CLASS = {"High": "verified", "Medium": "uncertain", "Low": "unsupported"}


def parse_critique(critique: str):
    """Turn the critic's 'PASS Reason: ...' / 'FAIL Reason: ...' text
    into a (verdict, reason) pair for the stamp badge."""
    if not critique:
        return "uncertain", ""
    match = re.match(r"\s*(PASS|FAIL)\s*Reason:\s*(.*)", critique, re.IGNORECASE | re.DOTALL)
    if not match:
        return "uncertain", critique.strip()
    verdict = "verified" if match.group(1).upper() == "PASS" else "unsupported"
    return verdict, match.group(2).strip()


VERDICT_LABEL = {
    "verified": "Supported by context",
    "uncertain": "Critic unclear",
    "unsupported": "Not supported",
}


# -----------------------------
# Sidebar — the shelf
# -----------------------------

with st.sidebar:
    st.markdown('<div class="archive-eyebrow">The Shelf</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Add documents", type=["pdf", "docx", "txt"],
        accept_multiple_files=True, label_visibility="collapsed",
    )

    if uploaded_files:
        for f in uploaded_files:
            st.markdown(
                f'<div class="shelf-card">{f.name}'
                f'<span class="doc-meta">queued</span></div>',
                unsafe_allow_html=True,
            )

        if st.button("Process documents"):
            with st.spinner("Indexing…"):
                st.session_state.pipeline.process_documents(uploaded_files)
                st.session_state.documents_processed = True
                st.session_state.doc_names = [f.name for f in uploaded_files]
                st.session_state.chat_history = []
            st.success("Documents indexed.")

    if st.session_state.documents_processed and st.session_state.doc_names:
        st.markdown('<div class="archive-eyebrow" style="margin-top:1rem;">Indexed</div>',
                    unsafe_allow_html=True)
        for name in st.session_state.doc_names:
            st.markdown(
                f'<div class="shelf-card">{name}<span class="doc-meta">ready</span></div>',
                unsafe_allow_html=True,
            )

    if not uploaded_files and not st.session_state.documents_processed:
        st.markdown(
            '<p style="color:#9BA3AE; font-size:0.82rem;">Nothing shelved yet — '
            "upload a PDF, DOCX, or TXT to begin.</p>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="archive-eyebrow" style="margin-top:1.6rem;">Session</div>',
                unsafe_allow_html=True)
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()


# -----------------------------
# Main — the case file
# -----------------------------

st.markdown('<div class="archive-title" style="font-size:1.6rem;">📇 Document Archive</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="archive-eyebrow">Ask a question — every answer cites its evidence</div>',
    unsafe_allow_html=True,
)

for msg in st.session_state.chat_history:
    role = msg["role"]
    st.markdown(f'<div class="msg-row {role}">', unsafe_allow_html=True)

    if role == "user":
        st.markdown(f'<div class="bubble user">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bubble assistant">{msg["content"]}', unsafe_allow_html=True)
        if "verdict" in msg:
            v = msg["verdict"]
            q = msg.get("retrieval_quality", "")
            st.markdown(
                f'<div class="stamp-row">'
                f'<span class="stamp {v}">{VERDICT_LABEL[v]}</span>'
                f'<span class="stamp {QUALITY_CLASS.get(q, "uncertain")}">retrieval: {q}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    if role == "assistant" and msg.get("sources"):
        with st.expander(
            f"Evidence · {len(msg['sources'])} chunk(s)"
        ):

            for i, chunk in enumerate(msg["sources"], start=1):

                score = chunk.get("hybrid_score", 0)
                text = chunk.get("text", "").strip()

                if len(text) > 400:
                    text = text[:400] + "..."

                st.markdown(
                    f"**CHUNK {i}** · `{chunk.get('filename', 'Unknown')}`"
                )

                st.caption(f"Relevance: {score:.3f}")

                st.write(text)

                st.divider()

question = st.chat_input("Ask a question about your documents…")

if question:
    st.session_state.chat_history.append({"role": "user", "content": question})

    if not st.session_state.documents_processed:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "⚠️ Upload and process at least one document first.",
        })
    else:
        with st.spinner("Thinking…"):
            answer, sources, retrieval_quality, critique = (
                st.session_state.pipeline.ask(question)
            )
        verdict, _reason = parse_critique(critique)
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "verdict": verdict,
            "retrieval_quality": retrieval_quality,
            "sources": sources,
        })
    st.rerun()