"""智能问题预测器 - 从切片内容推算用户可能提问的方向"""

import logging
import json
from typing import List, Dict

from ..config import settings
from ..rag.llm_client import llm

logger = logging.getLogger(__name__)

QUESTION_PROMPT = (
    "你是一名法律知识工程师。"
    "根据以下法律条文内容，预测用户可能会提出的3个问题。"
    "问题应符合以下要求：\n"
    "1. 必须是普通纳税人/企业可能会关心的实际问题\n"
    "2. 要覆盖条文的核心要点\n"
    "3. 用中文提问，简洁明确\n"
    "4. 以JSON数组格式输出，例如：[\"问题1\", \"问题2\", \"问题3\"]\n"
    "只输出JSON数组，不要其他内容。"
)


class QuestionPredictor:
    def predict(self, chunk_text: str) -> List[str]:
        """从文本切片预测用户可能的问题"""
        try:
            result = llm.chat(
                messages=[{"role": "user", "content": chunk_text}],
                system_prompt=QUESTION_PROMPT,
                temperature=0.3,
                max_tokens=300,
            )
            questions = self._parse_result(result)
            logger.info("生成 %d 个预测问题", len(questions))
            return questions
        except Exception as e:
            logger.warning("问题预测失败: %s", e)
            return []

    def predict_batch(self, chunks: List[Dict]) -> List[Dict]:
        """批量追加预测问题到切片中"""
        for chunk in chunks:
            questions = self.predict(chunk["text"])
            chunk["metadata"]["predicted_questions"] = "||".join(questions)
        return chunks

    def _parse_result(self, text: str) -> List[str]:
        text = text.strip()
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result[:settings.QUESTIONS_PER_CHUNK]
        except json.JSONDecodeError:
            pass
        lines = [line.strip().strip("-").strip('"') for line in text.split("\n") if line.strip()]
        return lines[:settings.QUESTIONS_PER_CHUNK]