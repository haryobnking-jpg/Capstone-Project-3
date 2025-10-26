# rag_tool.py
import os, textwrap, time
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint
from typing import List

load_dotenv()

# --- Setup koneksi ---
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION = os.getenv("QDRANT_COLLECTION", "Resume_Vectors")  # pastikan sama dengan yang kamu buat di Qdrant

openai_client = OpenAI(api_key=OPENAI_KEY)
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


# --- Fungsi untuk membuat embedding dari query ---
def get_query_embedding(query: str):
    result = openai_client.embeddings.create(model="text-embedding-3-small", input=query)
    return result.data[0].embedding


# --- Fungsi untuk ambil dokumen relevan dari Qdrant ---
def get_relevant_docs(query: str, top_k: int = 5):
    emb = get_query_embedding(query)
    results = qdrant.search(
        collection_name=COLLECTION,
        query_vector=emb,
        limit=top_k,
        with_payload=True
    )
    return results


# --- Bikin prompt dari hasil dokumen yang ditemukan ---
def build_prompt_from_docs(question: str, docs, max_context_chars=3000):
    header = (
        """Kamu adalah asisten HR profesional yang bertugas membantu tim rekrutmen 
    mengevaluasi data resume kandidat berdasarkan konteks berikut. 
    Jawablah secara objektif, singkat, dan gunakan bahasa formal. 
    Jika informasi tidak tersedia dalam data, katakan 'Data tidak ditemukan dalam resume.' 
    Tambahkan baris 'Sumber: [id dokumen]' di akhir jawaban.\n\n"""
    )
    context_parts = []
    used_ids = []
    total_len = 0

    for i, p in enumerate(docs):
        text = (p.payload.get("text") or "")[:2000]
        snippet = f"[{i+1}] id={p.id} category={p.payload.get('category','-')}\n{text}"
        total_len += len(snippet)
        if total_len > max_context_chars:
            break
        context_parts.append(snippet)
        used_ids.append(str(p.id))

    context = "\n\n".join(context_parts)
    prompt = f"{header}Context:\n{context}\n\nPertanyaan: {question}\n\nJawaban:"
    return prompt, used_ids


# --- Fungsi utama: generate jawaban dari GPT ---
def generate_answer(question: str, top_k=5, model="gpt-4o-mini"):
    docs = get_relevant_docs(question, top_k)
    if not docs:
        return {"answer": "Tidak ditemukan dokumen yang relevan.", "sources": []}
    
    prompt, used_ids = build_prompt_from_docs(question, docs)

    try:
        response = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Kamu adalah asisten HR yang menggunakan konteks dari data resume."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.0
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Terjadi error saat memanggil model: {e}"
        used_ids = [str(p.id) for p in docs]

    return {"answer": answer, "sources": used_ids}
