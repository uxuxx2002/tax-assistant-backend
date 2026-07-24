"""联网税法搜索器 —— 搜索 gov.cn / pkulaw 找到法律原文并返回链接"""

import logging
import re
from typing import List, Dict, Optional
from urllib.parse import quote

import httpx
from bs4 import BeautifulSoup

from ..config import settings

logger = logging.getLogger(__name__)

# 税法搜索源
SEARCH_SOURCES = [
    {
        "name": "国家法律法规数据库",
        "search_url": "https://flk.npc.gov.cn/search.html?searchword={query}",
        "base": "https://flk.npc.gov.cn",
        "domain": "flk.npc.gov.cn",
    },
    {
        "name": "中国政府网",
        "search_url": "https://sousuo.www.gov.cn/sousuo/search.shtml?code=17da70961a7&dataTypeId=107&sign=0c30a6ae-3df3-4c53-906e-3049edf51fe7&searchWord={query}",
        "base": "https://www.gov.cn",
        "domain": "www.gov.cn",
    },
]


class WebSearchResult:
    def __init__(self, title: str, snippet: str, url: str, source_name: str):
        self.title = title
        self.snippet = snippet
        self.url = url
        self.source_name = source_name

    def to_dict(self):
        return {
            "title": self.title,
            "snippet": self.snippet,
            "url": self.url,
            "source": self.source_name,
        }


class WebSearcher:
    def __init__(self):
        self.client = httpx.Client(
            timeout=settings.FETCH_TIMEOUT + 30,
            headers={"User-Agent": settings.FETCH_USER_AGENT},
            follow_redirects=True,
        )

    def search(self, search_query: str, max_results: int = 3) -> List[WebSearchResult]:
        """搜索税法相关网页"""
        all_results = []
        for source in SEARCH_SOURCES:
            try:
                results = self._search_source(source, search_query, max_results)
                all_results.extend(results)
                if len(all_results) >= max_results:
                    break
            except Exception as e:
                logger.warning("搜索 %s 失败: %s", source["name"], e)

        logger.info("联网搜索 '%s' 返回 %d 条结果", search_query, len(all_results))
        return all_results[:max_results]

    def _search_source(self, source: dict, query: str, max_results: int) -> List[WebSearchResult]:
        """在单个搜索源中搜索"""
        search_url = source["search_url"].format(query=quote(query))
        resp = self.client.get(search_url)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        links = soup.find_all("a", href=True)

        for a in links:
            href = a.get("href", "")
            title = a.get_text(strip=True)
            if not title or len(title) < 4:
                continue

            # 补全相对链接
            if href.startswith("/"):
                href = source["base"] + href
            elif not href.startswith("http"):
                continue

            # 只保留法律法规相关页面
            if not self._is_law_page(href, title):
                continue

            snippet = self._get_snippet(a)
            results.append(WebSearchResult(
                title=title,
                snippet=snippet,
                url=href,
                source_name=source["name"],
            ))

            if len(results) >= max_results:
                break

        return results

    def fetch_page_text(self, url: str) -> Optional[str]:
        """抓取搜索结果页面的法律文本"""
        try:
            resp = self.client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            text = re.sub(r"\n{3,}", "\n\n", text)
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            text = "\n".join(lines)
            # 只保留实质性内容
            if len(text) < 100:
                return None
            logger.info("抓取成功: %s (%d 字符)", url, len(text))
            return text
        except Exception as e:
            logger.error("抓取页面失败 %s: %s", url, e)
            return None

    def _is_law_page(self, url: str, title: str) -> bool:
        """判断是否是法律法规页面"""
        law_keywords = ["法", "条例", "规定", "办法", "细则", "公告", "通知", "税", "法律", "法规"]
        return any(kw in title for kw in law_keywords)

    def _get_snippet(self, a_tag) -> str:
        """从标签周围提取摘要文本"""
        parent = a_tag.parent
        if parent:
            text = parent.get_text(strip=True)
            if len(text) > len(a_tag.get_text(strip=True)):
                return text[:200]
        return ""

    def close(self):
        self.client.close()