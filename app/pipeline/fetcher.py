"""法律文本抓取器 - 从官方网站抓取法律法规全文"""

import logging
import re
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from ..config import settings

logger = logging.getLogger(__name__)

# 常用法律法规官方来源
LEGAL_SOURCES = {
    "企业所得税法": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc2NmJhYjA5NTk",
    "个人所得税法": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVjNDE2NTcyYzA5NTk",
    "公司法": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3OTU3YjY3YTAxNzk4ZDI3MDQ1YjA4Njg",
    "增值税暂行条例": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3NzZiYjA5NTk",
    "会计法": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3NzdjYjA5NTk",
    "税收征收管理法": "https://flk.npc.gov.cn/detail2.html?ZmY4MDgxODE3NTJiN2Q0YTAxNzVlNDc3ODhiYjA5NTk",
}


class LegalTextFetcher:
    def __init__(self):
        self.client = httpx.Client(
            timeout=settings.FETCH_TIMEOUT,
            headers={"User-Agent": settings.FETCH_USER_AGENT},
            follow_redirects=True,
        )

    def fetch(self, url: str) -> Optional[str]:
        """从 URL 抓取法律文本"""
        try:
            resp = self.client.get(url)
            resp.raise_for_status()
            text = self._extract_text(resp.text)
            logger.info("成功抓取: %s (%d 字符)", url, len(text))
            return text
        except Exception as e:
            logger.error("抓取失败 %s: %s", url, e)
            return None

    def fetch_by_name(self, name: str) -> Optional[str]:
        """按法律法规名称抓取"""
        if name in LEGAL_SOURCES:
            return self.fetch(LEGAL_SOURCES[name])
        logger.warning("未知法律法规: %s", name)
        return None

    def fetch_and_save(self, name: str, url: str) -> Optional[str]:
        """抓取并保存到本地文件"""
        text = self.fetch(url)
        if text:
            filepath = settings.RAW_DATA_DIR / f"{name}.txt"
            filepath.write_text(text, encoding="utf-8")
            logger.info("已保存到: %s", filepath)
        return text

    def _extract_text(self, html: str) -> str:
        """从 HTML 中提取法律文本"""
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"^\s+", "", text, flags=re.MULTILINE)
        return text.strip()

    def search_and_fetch(self, query: str) -> Optional[str]:
        """搜索未知法规并抓取（备用联网能力）"""
        search_url = f"https://www.gov.cn/search?q={query}"
        logger.info("搜索: %s", search_url)
        return self.fetch(search_url)

    def close(self):
        self.client.close()