"""向量数据库封装 —— 知识库 + 历史记录双集合"""

import logging, uuid, time
from typing import List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from ..config import settings

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=settings.CHROMA_DB_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._history = self._client.get_or_create_collection(
            name="tax_law_history",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("向量库已加载: 知识 %d + 历史 %d", self._collection.count(), self._history.count())

    # === 知识库 ===
    def add_chunks(self, chunks, metadata_list, ids=None):
        if not chunks: return []
        from ..rag.embedder import embedder
        if ids is None: ids = [str(uuid.uuid4()) for _ in chunks]
        emb = embedder.embed_texts(chunks)
        self._collection.add(documents=chunks, embeddings=emb, metadatas=metadata_list, ids=ids)
        logger.info("知识库 +%d 切片", len(chunks)); return ids

    def similarity_search(self, query, k=5, threshold=0.65):
        if self._collection.count() == 0: return []
        from ..rag.embedder import embedder
        qe = embedder.embed_query(query)
        r = self._collection.query(query_embeddings=[qe], n_results=k, include=["documents","metadatas","distances"])
        if not r["ids"] or not r["ids"][0]: return []
        items = []
        for i in range(len(r["ids"][0])):
            score = 1.0 - r["distances"][0][i]
            if score < threshold: continue
            m = r["metadatas"][0][i] or {}
            pq = m.pop("predicted_questions","").split("||"); pq = [q.strip() for q in pq if q.strip()]
            items.append({"id": r["ids"][0][i], "text": r["documents"][0][i], "metadata": m, "score": round(score,4), "predicted_questions": pq})
        return items

    def delete_by_source(self, source):
        r = self._collection.get(where={"source": source})
        if r["ids"]: self._collection.delete(ids=r["ids"]); return len(r["ids"])
        return 0

    def delete_single(self, chunk_id):
        try: self._collection.delete(ids=[chunk_id]); return True
        except: return False

    def update_single(self, chunk_id, text, metadata):
        from ..rag.embedder import embedder
        self._collection.update(ids=[chunk_id], documents=[text], metadatas=[metadata])
        # update embedding separately
        emb = embedder.embed_texts([text])
        self._collection.update(ids=[chunk_id], embeddings=emb)
        return True

    def get_slice(self, chunk_id):
        r = self._collection.get(ids=[chunk_id], include=["documents","metadatas"])
        if r["ids"]: return {"id": r["ids"][0], "text": r["documents"][0], "metadata": r["metadatas"][0]}
        return None

    def list_all(self):
        r = self._collection.get(include=["documents","metadatas"])
        if not r["ids"]: return []
        items = []
        for i in range(len(r["ids"])):
            m = r["metadatas"][i] or {}
            items.append({"id": r["ids"][i], "text": r["documents"][i][:200], "source": m.get("source",""), "title": m.get("title",""), "article": m.get("article","")})
        return items

    def count(self): return self._collection.count()

    # === 历史记录 ===
    def add_history(self, question, answer, predicted_questions=None):
        if not question or not answer: return
        from ..rag.embedder import embedder
        text = f"Q: {question}\nA: {answer}"
        emb = embedder.embed_texts([text])
        meta = {"question": question, "timestamp": str(int(time.time()))}
        if predicted_questions:
            meta["predicted_questions"] = "||".join(predicted_questions)
        self._history.add(documents=[text], embeddings=emb, metadatas=[meta], ids=[str(uuid.uuid4())])

    def search_history(self, query, k=3, threshold=0.6):
        if self._history.count() == 0: return []
        from ..rag.embedder import embedder
        qe = embedder.embed_query(query)
        r = self._history.query(query_embeddings=[qe], n_results=k, include=["documents","metadatas","distances"])
        if not r["ids"] or not r["ids"][0]: return []
        items = []
        for i in range(len(r["ids"][0])):
            score = 1.0 - r["distances"][0][i]
            if score < threshold: continue
            m = r["metadatas"][0][i] or {}
            items.append({"id": r["ids"][0][i], "text": r["documents"][0][i], "question": m.get("question",""), "timestamp": m.get("timestamp",""), "score": round(score,4)})
        return items

    def list_history(self):
        r = self._history.get(include=["documents","metadatas"])
        if not r["ids"]: return []
        items = []
        for i in range(len(r["ids"])):
            m = r["metadatas"][i] or {}
            items.append({"id": r["ids"][i], "question": m.get("question",""), "text": r["documents"][i][:300], "timestamp": m.get("timestamp","")})
        return sorted(items, key=lambda x: x.get("timestamp",""), reverse=True)

    def delete_history(self, hist_id):
        try: self._history.delete(ids=[hist_id]); return True
        except: return False

    @property
    def _history_collection(self): return self._history
    @property
    def _collection_ref(self): return self._collection


vector_store = VectorStore()