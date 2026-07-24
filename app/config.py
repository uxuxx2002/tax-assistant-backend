"""应用配置 + 运行时 API Key 管理"""

import json
import os
from pathlib import Path
from typing import Optional


class RuntimeConfig:
    """运行时配置（用户通过 API 设置的 Key 等）"""
    def __init__(self, data_dir: Path):
        self._file = data_dir / "runtime_config.json"
        self._data: dict = {}
        self._load()

    def _load(self):
        if self._file.exists():
            try:
                self._data = json.loads(self._file.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}
        else:
            self._data = {}

    def _save(self):
        self._file.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def api_key(self) -> Optional[str]:
        return self._data.get("deepseek_api_key") or os.getenv("DEEPSEEK_API_KEY", "")

    @api_key.setter
    def api_key(self, value: str):
        self._data["deepseek_api_key"] = value
        self._save()

    def to_dict(self):
        return {"has_api_key": bool(self.api_key)}


class Settings:
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    CHROMA_DB_DIR = str(DATA_DIR / "chroma_db")

    # DeepSeek 配置（运行时可覆盖）
    DEEPSEEK_BASE_URL: str = os.getenv(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
    )
    DEEPSEEK_CHAT_MODEL: str = os.getenv(
        "DEEPSEEK_CHAT_MODEL", "deepseek-v4-flash"
    )
    DEEPSEEK_EMBEDDING_MODEL: str = os.getenv(
        "DEEPSEEK_EMBEDDING_MODEL", "deepseek-embedding"
    )

    FALLBACK_EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"
    COLLECTION_NAME: str = "tax_law_chunks"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K_RETRIEVAL: int = 5
    SIMILARITY_THRESHOLD: float = 0.65
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    FETCH_TIMEOUT: int = 30
    FETCH_USER_AGENT: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36"
    )
    QUESTIONS_PER_CHUNK: int = 3


settings = Settings()
runtime = RuntimeConfig(settings.DATA_DIR)