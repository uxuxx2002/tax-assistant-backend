"""DeepSeek V4 Flash API 客户端（OpenAI 兼容接口，支持运行时切换 Key）"""

import logging
from typing import List, Optional

from openai import OpenAI

from ..config import settings, runtime

logger = logging.getLogger(__name__)


class DeepSeekClient:
    def __init__(self):
        self._client: Optional[OpenAI] = None

    def _build_client(self) -> OpenAI:
        """每次调用重新构建客户端，确保使用最新的 API Key"""
        api_key = runtime.api_key
        if not api_key:
            raise ValueError(
                "DeepSeek API Key 未设置。请在 App 设置页输入你的 API Key。"
            )
        return OpenAI(
            api_key=api_key,
            base_url=settings.DEEPSEEK_BASE_URL,
        )

    def chat(
        self,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """调用 DeepSeek 对话模型"""
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        client = self._build_client()
        try:
            response = client.chat.completions.create(
                model=settings.DEEPSEEK_CHAT_MODEL,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error("DeepSeek API 调用失败: %s", e)
            raise

    def is_available(self) -> bool:
        """检查 API Key 是否已配置"""
        return bool(runtime.api_key)


llm = DeepSeekClient()