"""Maintenance copilot chat grounded in fleet data and manuals."""

from __future__ import annotations

import components as ui
import streamlit as st

platform = ui.page_header(
    "Maintenance copilot",
    "Ask about engine health, priorities, work orders or procedures. Answers cite the manuals.",
)

if "copilot" not in st.session_state:
    st.session_state["copilot"] = platform.copilot()
    st.session_state["chat"] = []
copilot = st.session_state["copilot"]

side, _ = st.columns([1, 3])
if side.button("New conversation"):
    st.session_state["copilot"] = platform.copilot()  # also refreshes fleet context
    st.session_state["chat"] = []
    st.rerun()
st.caption(f"Provider: {type(copilot.provider).__name__}")

for message in st.session_state["chat"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + "; ".join(message["sources"]))

if not st.session_state["chat"]:
    st.caption(
        "Try: *Which engines need attention first?* - *What is wrong with ENG-031?* - "
        "*How do I do a borescope inspection?*"
    )

question = st.chat_input("Ask the copilot")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["chat"]]
    st.session_state["chat"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        answer = copilot.ask(question, history=history)
        st.markdown(answer.text)
        if answer.sources:
            st.caption("Sources: " + "; ".join(answer.sources))
    st.session_state["chat"].append(
        {"role": "assistant", "content": answer.text, "sources": answer.sources}
    )
