"""RAG 检索器 - 知识库 + 历史库 + 联网搜索"""

import logging
from ..config import settings
from ..database.vector_store import vector_store
from ..pipeline.query_analyzer import analyzer
from ..pipeline.web_searcher import WebSearcher
from ..pipeline.slicer import DocumentSlicer
from ..pipeline.question_predictor import QuestionPredictor
from .llm_client import llm

logger = logging.getLogger(__name__)

RAG_PROMPT = "你是中国税务法律专家助手。根据提供的法律条文回答用户问题。回答必须基于条文。"
FALLBACK_PROMPT = "你是中国税务法律专家助手。本次回答基于你的专业知识。请在末尾加上：「以上回答基于AI知识库，建议查阅最新法规或访问 flk.npc.gov.cn 核实原文。」"
WEB_PROMPT = "你是中国税务法律专家助手。以下是从互联网搜索到的法律条文原文。请基于原文回答，引用法规名称和链接。"

def build_rag_context(results):
    sections = []
    for i, r in enumerate(results, 1):
        parts = ["【参考条文 %d】\n%s" % (i, r["text"])]
        src = r.get("metadata",{}).get("source","") or r.get("source","")
        if src: parts.append("来源: " + src)
        pq = r.get("predicted_questions",[])
        if pq: parts.append("相关问题: " + "; ".join(pq[:3]))
        parts.append("匹配度: %.2f" % round(r.get("score",0), 2))
        sections.append("\n".join(parts))
    return "\n\n".join(sections)

class Retriever:
    def full_pipeline(self, query: str) -> dict:
        log = []

        # Step 0: LLM-A 分析
        a = analyzer.analyze(query)
        if not a.get("is_tax_law_question",True):
            return {"source":"non_tax","answer":"我是税务法律助手，请提出税务相关问题。","matched_chunks":0,"results":[],"web_results":[],"pipeline":log}
        refined = a.get("refined_query", query)
        log.append({"step":"query_analysis","intent":a.get("intent",""),"concepts":a.get("law_concepts",[]),"refined":refined})

        # Step 1: 知识库检索
        results = vector_store.similarity_search(refined)
        # 也搜历史库
        hist = vector_store.search_history(refined)

        if results:
            log.append({"step":"vector_match","count":len(results)})
            ans = self._answer_rag(query, results, RAG_PROMPT)
            # 存历史
            pq = self._predict_questions(ans)
            vector_store.add_history(query, ans, pq)
            log.append({"step":"history_saved"})
            return {"source":"vector_db","answer":ans,"matched_chunks":len(results),"results":self._sanitize(results),"web_results":[],"pipeline":log}

        if hist:
            log.append({"step":"history_match","count":len(hist)})
            # 用历史回答
            ctx = "\n\n".join(["Q: %s\nA: %s" % (h.get("question",""), h["text"].replace("Q:","").replace("A:","",1).strip()[:300]) for h in hist])
            um = "用户问题: %s\n\n相关历史记录:\n%s\n\n请基于历史记录和你的知识回答。" % (query, ctx)
            ans = llm.chat(messages=[{"role":"user","content":um}], system_prompt=RAG_PROMPT)
            pq = self._predict_questions(ans)
            vector_store.add_history(query, ans, pq)
            log.append({"step":"history_saved"})
            return {"source":"history","answer":ans,"matched_chunks":len(hist),"results":[],"web_results":[],"pipeline":log}

        log.append({"step":"vector_no_match"})

        # Step 2: 联网搜索
        ws = a.get("web_search_query", refined)
        wr = self._web_search(ws)
        if wr:
            log.append({"step":"web_search","count":len(wr)})
            self._auto_ingest(wr, a)
            log.append({"step":"auto_ingest"})
            cp = "\n\n".join(["【来源 %d】%s\n链接: %s\n%s" % (i+1, w["title"],w["url"],w.get("text","")[:500]) for i,w in enumerate(wr)])
            um = "用户问题: %s\n\n搜索到的法律条文:\n%s\n\n请基于条文及链接回答，引用法规名称和链接。" % (query, cp)
            ans = llm.chat(messages=[{"role":"user","content":um}], system_prompt=WEB_PROMPT)
            pq = self._predict_questions(ans)
            vector_store.add_history(query, ans, pq)
            log.append({"step":"history_saved"})
            return {"source":"web_search","answer":ans,"matched_chunks":0,"results":[],"web_results":wr,"pipeline":log}

        # Step 3: LLM 兜底
        log.append({"step":"web_no_result"}); log.append({"step":"llm_fallback"})
        ans = self._answer_direct(query)
        pq = self._predict_questions(ans)
        vector_store.add_history(query, ans, pq)
        log.append({"step":"history_saved"})
        return {"source":"llm_knowledge","answer":ans,"matched_chunks":0,"results":[],"web_results":[],"pipeline":log}

    def _answer_rag(self, q, results, sp):
        return llm.chat(messages=[{"role":"user","content":"用户问题: %s\n\n法律条文:\n%s\n\n请基于条文回答。" % (q, build_rag_context(results))}], system_prompt=sp)
    def _answer_direct(self, q):
        return llm.chat(messages=[{"role":"user","content":q}], system_prompt=FALLBACK_PROMPT)
    def _predict_questions(self, answer):
        try:
            r = llm.chat(messages=[{"role":"user","content":"根据以下回答，预测用户可能追问的2个问题，用JSON数组返回如[\"问题1\",\"问题2\"]，只返回JSON。\n\n回答: %s" % answer[:500]}], system_prompt="你是法律知识工程师。", temperature=0.3, max_tokens=200)
            import json
            if "[" in r and "]" in r:
                s = r[r.index("["):r.index("]")+1]
                return json.loads(s)[:3]
        except: pass
        return []
    def _web_search(self, q):
        s = WebSearcher()
        try:
            rr = s.search(q, 3)
            return [{"title":r.title,"snippet":r.snippet,"url":r.url,"source":r.source_name,"text":s.fetch_page_text(r.url) or r.snippet} for r in rr[:2]]
        except: return []
        finally: s.close()
    def _auto_ingest(self, wr, a):
        slicer = DocumentSlicer(); pred = QuestionPredictor()
        for w in wr:
            t = w.get("text","")
            if not t or len(t)<100: continue
            title = w.get("title","web"); src = "web:"+w.get("source","unknown")
            chunks = slicer.slice_document(t, source=src, title=title)
            chunks = pred.predict_batch(chunks)
            vector_store.add_chunks([c["text"] for c in chunks], [c["metadata"] for c in chunks])
    def _sanitize(self, results):
        return [{"id":r.get("id",""),"text":r.get("text","")[:500],"score":r.get("score",0),"source":r.get("metadata",{}).get("source",""),"article":r.get("metadata",{}).get("article",""),"predicted_questions":r.get("predicted_questions",[])} for r in results]

retriever = Retriever()