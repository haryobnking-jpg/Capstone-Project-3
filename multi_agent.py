# multi_agent.py
import os
import time
from typing import List, Dict, Any, Optional

# LangChain / Qdrant imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.chains import RetrievalQA


# --------------------------
# Helper: build RetrievalQA agent (langchain)
# --------------------------
def make_qa_chain(
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    collection: Optional[str] = None,
    k: int = 5,
    llm_model: str = "gpt-4o-mini",
):
    """
    Build and return a LangChain RetrievalQA chain connected to Qdrant.
    """
    QDRANT_URL = qdrant_url or os.getenv("QDRANT_URL")
    QDRANT_API_KEY = qdrant_api_key or os.getenv("QDRANT_API_KEY")
    COLLECTION = collection or os.getenv("QDRANT_COLLECTION", "Resume_Vectors")

    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = QdrantVectorStore(client=qdrant, collection_name=COLLECTION, embeddings=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = ChatOpenAI(model_name=llm_model, temperature=0.0)

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
    return qa_chain

# --------------------------
# Summarizer Agent (simple wrapper using the same LLM)
# --------------------------
class SummarizerAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(model_name=model, temperature=0.0)

    def summarize(self, text: str, max_bullets: int = 5) -> str:
        """
        Return a short bullet-list summary for given text.
        Uses the LLM directly by prompting via a short instruction.
        """
        prompt = (
            "Ringkas informasi berikut menjadi 3-6 bullet singkat (bahasa Indonesia). "
            "Fokus pada pengalaman utama, skill kunci, dan pencapaian.\n\n"
            f"TEKS:\n{text}"
        )
        # Using ChatOpenAI via a simple chain call (langchain handles it)
        res = self.llm.chat([{"role": "user", "content": prompt}])
        # `res` structure depends on langchain binding; we attempt to extract text
        try:
            content = res.choices[0].message.content.strip()
        except Exception:
            # fallback: try attribute access
            content = getattr(res, "content", str(res))
        return content

# --------------------------
# Controller Agent: orchestrator (Multi-Agent facade)
# --------------------------
class ControllerAgent:
    """
    Orchestrates retrieval (RetrievalQA), post-processing, summarization,
    and returns a consistent dict for UI:
      {
        final_answer, sources, tool_messages, summary, meta
      }
    """
    def __init__(self, k: int = 5, llm_model: str = "gpt-4o-mini"):
        # build the core QA chain (RetrieverAgent)
        self.qa_chain = make_qa_chain(k=k, llm_model=llm_model)
        # SummarizerAgent
        self.summarizer = SummarizerAgent(model=llm_model)
        # lightweight session history
        self.history: List[Dict[str, Any]] = []

    def _format_tool_messages(self, source_documents: List[Any]) -> List[str]:
        msgs = []
        for doc in source_documents:
            doc_id = doc.metadata.get("id", "unknown")
            cat = doc.metadata.get("category", "-")
            snippet = doc.page_content[:200].replace("\n", " ")
            msgs.append(f"id={doc_id} | category={cat} | text={snippet}")
        return msgs

    def chat(self, question: str, summarize: bool = False) -> Dict[str, Any]:
        """
        Main entrypoint: run retrievalQA, post-process, optional summarization.
        Returns dict ready for Streamlit UI.
        """
        start = time.time()
        # run the QA chain (langchain returns a dict with 'result' and 'source_documents')
        result = self.qa_chain({"query": question})
        latency = time.time() - start

        answer = result.get("result") or ""
        source_docs = result.get("source_documents", []) or []

        tool_messages = self._format_tool_messages(source_docs)
        sources = [str(d.metadata.get("id", "unknown")) for d in source_docs]

        # Post-processing: fallback if no docs / low confidence
        final_answer = answer
        if (not source_docs) or ("Tidak ditemukan" in answer or "tidak ditemukan" in answer.lower()):
            final_answer = "Maaf, data tidak ditemukan dalam dataset resume."

        summary_text = None
        if summarize:
            # prefer summarizing the final answer (if present) else concatenate snippets
            text_for_summary = final_answer if final_answer else " ".join([d.page_content for d in source_docs])
            # guard: if text is short, skip summarization
            if text_for_summary and len(text_for_summary) > 50:
                try:
                    summary_text = self.summarizer.summarize(text_for_summary)
                except Exception as e:
                    summary_text = f"Error saat summarizing: {e}"

        # meta (tokens/price placeholders; LangChain may expose more in chain metadata)
        meta = {
            "retrieval_time_s": round(latency, 3),
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "price": 0
        }

        record = {
            "question": question,
            "final_answer": final_answer,
            "sources": sources,
            "summary": summary_text,
            "timestamp": time.time()
        }
        self.history.append(record)

        return {
            "final_answer": final_answer,
            "sources": sources,
            "tool_messages": tool_messages,
            "summary": summary_text,
            "meta": meta
        }
