"""LLM-A: 问题分析器 —— 理解用户意图、提纯问题、生成检索关键词"""

import json
import logging

from ..rag.llm_client import llm

logger = logging.getLogger(__name__)

ANALYZER_PROMPT = (
    "你是一名中国税务法律分析专家。你的任务是分析用户提出的税务法律问题，"
    "理解其真实意图和法律需求。\n\n"
    "请按以下JSON格式输出分析结果：\n"
    '{\n'
    '  "intent": "用户问这个问题的真实目的（一句话）",\n'
    '  "law_concepts": ["涉及的法律概念1", "概念2"],\n'
    '  "law_names": ["可能涉及的法律名称1", "法律名称2"],\n'
    '  "refined_query": "提纯后的检索用查询语句",\n'
    '  "web_search_query": "用于在政府网站搜索的查询关键词",\n'
    '  "is_tax_law_question": true/false\n'
    '}\n\n'
    "注意：\n"
    "1. refined_query 要包含具体的法律术语，便于向量检索\n"
    "2. web_search_query 要适合在搜索引擎中查找法律法规原文\n"
    "3. 如果用户问的不是税务法律问题，is_tax_law_question 设为 false\n"
    "只输出JSON，不要其他内容。"
)


class QueryAnalyzer:
    def __init__(self):
        self._cache = {}  # 简单缓存，避免重复分析相同问题

    def analyze(self, user_query: str) -> dict:
        """分析用户问题，返回结构化分析结果"""
        if user_query in self._cache:
            return self._cache[user_query]

        try:
            result = llm.chat(
                messages=[{"role": "user", "content": user_query}],
                system_prompt=ANALYZER_PROMPT,
                temperature=0.3,
                max_tokens=500,
            )
            analysis = self._parse_json(result)
            analysis["_raw_query"] = user_query
            logger.info(
                "问题分析完成: 意图=%s, 概念=%s",
                analysis.get("intent", "?"),
                ", ".join(analysis.get("law_concepts", [])),
            )
            self._cache[user_query] = analysis
            return analysis
        except Exception as e:
            logger.warning("问题分析失败，使用原始查询: %s", e)
            return {
                "intent": user_query,
                "law_concepts": [],
                "law_names": [],
                "refined_query": user_query,
                "web_search_query": user_query,
                "is_tax_law_question": True,
                "_raw_query": user_query,
            }

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        # 尝试提取JSON
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            text = text[start:end].strip()
        return json.loads(text)


analyzer = QueryAnalyzer()