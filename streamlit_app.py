"""streamlit chat UI w/ inline citation popovers."""
from __future__ import annotations

import os
import re

import streamlit as st

from src.pipeline import ask as pipeline_ask
from src.schema import AnswerWithCitations


st.set_page_config(page_title="policy Q&A", layout="wide")
st.title("policy Q&A")
st.caption("answers come with citations back to the source paragraph.")


with st.sidebar:
    st.markdown("### settings")
    st.text(f"OPENAI_API_KEY: {'set' if os.environ.get('OPENAI_API_KEY') else 'NOT SET'}")
    st.markdown(
        "Type a question. The model will only answer using ingested policy documents."
    )

if "history" not in st.session_state:
    st.session_state.history = []


def render_answer_block(ans: AnswerWithCitations) -> None:
    if ans.refusal:
        st.warning(ans.answer)
        return
    by_id = {c.chunk_id: c for c in ans.citations}
    pieces = re.split(r"(\[#[a-f0-9]{6,32}\])", ans.answer)
    for piece in pieces:
        m = re.match(r"\[#([a-f0-9]{6,32})\]", piece)
        if m and m.group(1) in by_id:
            cid = m.group(1)
            cit = by_id[cid]
            label = f"[{cit.title}{(' p.' + str(cit.page)) if cit.page else ''}]"
            with st.popover(label):
                st.markdown(f"**doc**: {cit.title}")
                if cit.section:
                    st.markdown(f"**section**: {cit.section}")
                if cit.page:
                    st.markdown(f"**page**: {cit.page}")
                if cit.quote:
                    st.markdown(f"> {cit.quote}")
        else:
            st.write(piece, unsafe_allow_html=False)


for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        if turn["role"] == "assistant" and "answer" in turn:
            render_answer_block(turn["answer"])
        else:
            st.write(turn["text"])

q = st.chat_input("ask about a policy")
if q:
    st.session_state.history.append({"role": "user", "text": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("thinking"):
            try:
                ans = pipeline_ask(q)
            except Exception as e:
                st.error(f"failed: {e}")
                ans = None
        if ans is not None:
            render_answer_block(ans)
            st.session_state.history.append({"role": "assistant", "text": ans.answer, "answer": ans})
