"""嵌入服务 - 默认使用本地 BGE 中文模型"""

import logging
from typing import List, Optional

from ..config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self):
        self._local_embedder = None
        self._ready = False

    def _ensure_loaded(self):
        """懒加载本地嵌入模型"""
        if self._ready:
            return
        try:
            from sentence_transformers import SentenceTransformer
            model_name = settings.FALLBACK_EMBEDDING_MODEL
            logger.info("正在加载本地嵌入模型: %s ...", model_name)
            self._local_embedder = SentenceTransformer(model_name)
            self._ready = True
            logger.info("本地嵌入模型加载完成")
        except Exception as e:
            logger.error("本地嵌入模型加载失败: %s", e)
            raise RuntimeError("无法加载嵌入模型，请检查网络连接（首次需下载模型）: " + str(e))

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        self._ensure_loaded()
        embeddings = self._local_embedder.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        results = self.embed_texts([text])
        return results[0] if results else []


embedder = EmbeddingService()