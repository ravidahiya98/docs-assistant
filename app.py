"""Lesson 7: the web page.

.venv/bin/streamlit run app.py
"""

import streamlit as st

from assistant import Answer, ask
from llm import LLMError
from store import build_index

EXAMPLES = [
    "Can I return a gift card?",
    "How do I get rid of the white crust in my kettle?",
    "Do you sell toasters?",
]


@st.cache_resource(show_spinner="Reading the documents...")
def prepare_index() -> int:
    """Streamlit reruns this file on every click. The cache makes this run only once."""
    return build_index()


def show_answer(answer: Answer):
    st.markdown(answer.text.replace("$", r"\$"))  # a bare $ would start a maths formula
    if answer.citations:
        with st.expander("Sources"):
            for chunk in answer.citations:
                st.markdown(f"**{chunk.label}**")
                st.text(chunk.text.partition("\n")[2])


st.set_page_config(page_title="Zentro help", page_icon="💬")
st.title("Zentro help")
st.caption(
    "Answers come only from the shop's documents, with sources. "
    "Each question is answered on its own, without memory of earlier ones."
)

try:
    prepare_index()
except LLMError as error:
    st.error(str(error))
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

clicked = None
if not st.session_state.history:
    for example in EXAMPLES:
        if st.button(example):
            clicked = example

question = st.chat_input("Ask about orders, returns or products") or clicked

for old_question, old_answer in st.session_state.history:
    st.chat_message("user").text(old_question)
    with st.chat_message("assistant"):
        show_answer(old_answer)

if question:
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking it up..."):
                answer = ask(question)
        except LLMError as error:
            st.error(str(error))
            st.stop()
    st.session_state.history.append((question, answer))
    st.rerun()  # redraw from the history, without the example buttons
