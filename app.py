import streamlit as st

from rag_core import (
    build_context,
    build_messages,
    find_relevant,
    initialize_manager,
    load_chat_model,
    load_chunks_from_database,
    load_embedding_model,
)

st.set_page_config(page_title="RAG, Explained", page_icon="✨", layout="centered")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 50% -10%, rgba(59,130,246,0.14), transparent 45%),
        radial-gradient(circle at 100% 100%, rgba(96,165,250,0.05), transparent 50%),
        #0A0A0B;
}

#MainMenu, footer {visibility: hidden;}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    visibility: hidden;
}

.block-container {
    padding-top: 3rem;
    max-width: 720px;
}

h1 {
    font-family: 'Space Grotesk', -apple-system, sans-serif !important;
    font-weight: 700 !important;
    font-size: 2.9rem !important;
    letter-spacing: -0.03em !important;
    text-align: center;
    background: linear-gradient(135deg, #FAFAFA 0%, #A1A1AA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

[data-testid="stCaptionContainer"] {
    text-align: center;
    color: #A1A1AA;
    font-size: 1.05rem;
    max-width: 520px;
    margin: 0 auto 2.5rem auto;
}

.stChatMessage {
    background-color: #18181B;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.4), 0 16px 36px rgba(0,0,0,0.25);
    padding: 0.25rem 0.5rem;
    margin-bottom: 0.75rem;
}

.stButton button {
    background-color: #18181B;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    color: #D4D4D8;
    font-weight: 500;
    padding: 0.6rem 1rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.3);
    transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease, color 180ms ease;
}

.stButton button:hover {
    border-color: #60A5FA;
    color: #60A5FA;
    transform: translateY(-2px);
    box-shadow: 0 4px 14px rgba(59,130,246,0.25), 0 14px 28px rgba(59,130,246,0.15);
}

[data-testid="stTextInput"] input {
    background-color: #18181B !important;
    color: #E4E4E7 !important;
    border-radius: 14px !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    padding: 0.85rem 1.1rem !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.3);
}

[data-testid="stTextInput"] input:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.25) !important;
}

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 18px rgba(59,130,246,0.35) !important;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, #60A5FA 0%, #3B82F6 100%) !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 22px rgba(59,130,246,0.45) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EXAMPLE_QUESTIONS = [
    "What is retrieval-augmented generation?",
    "What is Foundry Local?",
    "How does embedding-based search work?",
]


@st.cache_resource(show_spinner="Loading models…")
def load_pipeline():
    manager = initialize_manager()
    embedding_model, embedding_client = load_embedding_model(manager)
    chat_model, chat_client = load_chat_model(manager)
    documents, doc_embeddings, sources = load_chunks_from_database()
    return embedding_client, chat_client, documents, doc_embeddings, sources


embedding_client, chat_client, documents, doc_embeddings, sources = load_pipeline()

st.title("RAG, Explained")
st.caption(
    "Ask about retrieval-augmented generation, Foundry Local, embeddings, or "
    "prompt engineering — answered entirely on this device."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.write("Try asking:")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, question in zip(columns, EXAMPLE_QUESTIONS):
        if column.button(question, use_container_width=True):
            st.session_state.pending_question = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

with st.form("ask_form", clear_on_submit=True):
    input_col, button_col = st.columns([5, 1])
    with input_col:
        typed_question = st.text_input(
            "Ask a question",
            placeholder="Ask a question…",
            label_visibility="collapsed",
        )
    with button_col:
        asked = st.form_submit_button("Ask", use_container_width=True)

query = None
if asked and typed_question.strip():
    query = typed_question.strip()
elif "pending_question" in st.session_state:
    query = st.session_state.pop("pending_question")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Embed the query and retrieve the most relevant chunks.
    query_response = embedding_client.generate_embedding(query)
    query_embedding = query_response.data[0].embedding
    results = find_relevant(query_embedding, doc_embeddings, top_k=2)
    context = build_context(documents, sources, results)
    messages = build_messages(query, context)
    used_sources = list(dict.fromkeys(sources[i] for i, _ in results))

    def stream_answer():
        for chunk in chat_client.complete_streaming_chat(messages):
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    yield content

    with st.chat_message("assistant"):
        answer = st.write_stream(stream_answer())
        st.caption("Sources: " + ", ".join(used_sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": used_sources}
    )
    st.rerun()
