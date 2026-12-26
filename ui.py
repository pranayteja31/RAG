import json
import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
history = st.session_state.setdefault("history", [])


def show_sources(sources):
    for source in sources:
        with st.expander(source["label"]):
            st.text(source["text"])


st.title("Ask your documents")

with st.sidebar:
    key = st.text_input("Upload key", type="password")
    upload = st.file_uploader("Add a document", type=["pdf", "txt", "csv", "xlsx", "docx", "json"],
                              max_upload_size=10)  # MB, same limit as the API
    if upload and st.button("Upload"):
        with st.spinner("Indexing..."):
            r = httpx.post(f"{API}/ingest", files={"file": (upload.name, upload.getvalue())},
                           headers={"x-api-key": key}, timeout=600)
        if r.is_success:
            st.success("Added")
        else:
            is_json = r.headers.get("content-type", "").startswith("application/json")
            st.error(r.json()["detail"] if is_json else f"Upload failed ({r.status_code})")

for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask a question", max_chars=1000):
    with st.chat_message("user"):
        st.markdown(question)
    body = {
        "question": question,
        "history": [{"role": m["role"], "content": m["content"][:8000]} for m in history[-6:]],
    }
    sources, failed = [], []

    def tokens():
        with httpx.stream("POST", f"{API}/query", json=body, timeout=120) as r:
            if r.status_code != 200:
                r.read()
                failed.append(True)
                yield f"Error {r.status_code}: {r.text}"
                return
            for line in r.iter_lines():
                event = json.loads(line)
                if event["type"] == "sources":
                    sources.extend(event["sources"])
                    continue
                if event["type"] == "error":
                    failed.append(True)
                yield event["text"]

    with st.chat_message("assistant"):
        answer = st.write_stream(tokens())
        show_sources(sources)

    if not failed:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer, "sources": sources})