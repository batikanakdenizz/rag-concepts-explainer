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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #F8FAFC;
}

#MainMenu, footer, header {visibility: hidden;}

h1 {
    font-weight: 700;
    color: #1E293B;
    letter-spacing: -0.02em;
}

[data-testid="stCaptionContainer"] {
    color: #64748B;
}

.stChatMessage {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
}

[data-testid="stChatInput"] textarea {
    border-radius: 12px;
}

.stButton button {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    color: #1E293B;
    transition: border-color 200ms ease, color 200ms ease;
}

.stButton button:hover {
    border-color: #2563EB;
    color: #2563EB;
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
        if column.button(question):
            st.session_state.pending_question = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

query = st.chat_input("Ask a question…") or st.session_state.pop("pending_question", None)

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
    used_sources = [sources[i] for i, _ in results]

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
