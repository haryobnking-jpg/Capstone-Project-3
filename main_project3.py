import os
import streamlit as st
#from dotenv import load_dotenv

QDRANT_URL = st.secrets["QDRANT_URL"]
QDRANT_API_KEY = st.secrets["QDRANT_API_KEY"]
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

from multi_agent import ControllerAgent
from rag_tool import openai_client
from rag_tool import generate_answer
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.tools import tool

st.write(st.secrets)
#load_dotenv()
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key = OPENAI_API_KEY
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key = OPENAI_API_KEY)

collection_name = "Resume_Vectors"
qdrant = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=collection_name,
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

@tool
def get_relevant_docs(question):
  """Use this tool to get resume data from Qdrant via RAG."""
  result = generate_answer(question)
  return result

@tool
def retriever_tool(question: str, top_k: int = 5):
    """
    Retriever tool: wrapper sederhana di atas rag_tool.generate_answer.
    Mengembalikan dict: {"answer": ..., "sources": [...]}
    Gunakan ini bila agent perlu melakukan retrieval + generation langsung.
    """
    # panggil pipeline RAG yang sudah ada
    result = generate_answer(question, top_k=top_k)
    return result

@tool
def summarizer_tool(text: str, max_tokens: int = 200, model: str = "gpt-4o-mini"):
    """
    Summarizer tool: minta model buat ringkas teks (mis. hasil retrieval).
    Mengembalikan string ringkasan.
    """
    system_msg = (
        "Kamu adalah asisten HR yang merangkum informasi resume secara ringkas dan objektif. "
        "Hasil ringkasan harus berupa 3-6 bullet singkat: pengalaman utama, skill kunci, pencapaian."
    )

    user_msg = (
        "Ringkas teks berikut menjadi 3-6 bullet singkat (bahasa Indonesia). "
        "Jika informasi tidak tersedia, tulis 'Tidak tersedia'.\n\n"
        f"TEKS:\n{text}"
    )

    try:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ],
            max_tokens=max_tokens,
            temperature=0.0
        )
        summary = resp.choices[0].message.content.strip()
    except Exception as e:
        summary = f"Error saat summarizing: {e}"

    return summary

tools = [get_relevant_docs,retriever_tool,summarizer_tool]

st.title("Chatbot HR Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Buat satu controller untuk mengatur semua agent
if "controller" not in st.session_state:
    # buat controller (multi-agent) sekali saja
    st.session_state.controller = ControllerAgent(k=5, llm_model="gpt-4o-mini")

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# === Input dari user ===
prompt = st.text_input("Tanyakan sesuatu tentang data resume:")

if st.button("Kirim"):
    if not prompt.strip():
        st.warning("Masukkan pertanyaan dulu ya!")
    else:
        # tampilkan user message di chat UI
        with st.chat_message("Human"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "Human", "content": prompt})

        # panggil controller (multi-agent)
        with st.chat_message("AI"):
            with st.spinner("Sedang mencari jawaban dari data..."):
                result = st.session_state.controller.chat(prompt, summarize=True)

                answer = result.get("final_answer", "Maaf, terjadi kesalahan.")
                summary = result.get("summary")
                sources = result.get("sources", [])
                tool_msgs = result.get("tool_messages", [])
                meta = result.get("meta", {})

                # tampilkan jawaban utama
                st.markdown(f"**Asisten:** {answer}")

                # tampilkan ringkasan (optional)
                if summary:
                    with st.expander("📄 Ringkasan singkat"):
                        st.markdown(summary)

                # tampilkan Tool Calls (dok snippets)
                with st.expander("Tool Calls:"):
                    if tool_msgs:
                        for t in tool_msgs:
                            st.code(t)
                    else:
                        st.write("No tool calls")

                # tampilkan sumber dokumen
                if sources:
                    st.markdown("**Sumber:** " + ", ".join(sources))

                # simpan ke riwayat session
                st.session_state.messages.append({
                    "role": "AI",
                    "content": answer,
                    "summary": summary,
                    "sources": sources,
                    "meta": meta
                })

# Tampilkan riwayat chat (last 20)
for msg in st.session_state.messages[-20:]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("summary"):
            st.markdown(f"📄 **Ringkasan:** {msg['summary']}")
        if msg.get("sources"):
            st.markdown("**Sumber:** " + ", ".join(msg["sources"]))
