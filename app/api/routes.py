"""API 路由 —— 完整功能"""

import logging, traceback, time, uuid
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from ..config import settings, runtime
from ..database.vector_store import vector_store
from ..rag.retriever import retriever
from ..rag.llm_client import llm
from ..pipeline.slicer import DocumentSlicer
from ..pipeline.legal_chunker import parse_legal_document
from ..pipeline.question_predictor import QuestionPredictor

logger = logging.getLogger(__name__); router = APIRouter(prefix="/api", tags=["税务助手"])
BASE = Path(__file__).resolve().parent.parent.parent.parent

class QueryReq(BaseModel): query: str; top_k: Optional[int] = None
class FetchReq(BaseModel): name: str; url: str; title: Optional[str] = None
class IngestReq(BaseModel): text: str; source: str; title: str
class KeyReq(BaseModel): api_key: str
class SliceUpdate(BaseModel): text: str; source: str; title: str
class ManualSlice(BaseModel): text: str; source: str; title: str

# ===== PWA =====
@router.get("/manifest.json", include_in_schema=False)
async def manifest(): return FileResponse(BASE/"manifest.json", media_type="application/json")
@router.get("/sw.js", include_in_schema=False)
async def sw(): return FileResponse(BASE/"sw.js", media_type="application/javascript")

# ===== 配置 =====
@router.get("/config", summary="获取配置状态")
async def config():
    return {"has_api_key": runtime.to_dict()["has_api_key"], "api_base_url": settings.DEEPSEEK_BASE_URL,
            "model": settings.DEEPSEEK_CHAT_MODEL, "total_chunks": vector_store.count(), "llm_available": llm.is_available()}
@router.post("/config/api-key", summary="设置 API Key")
async def set_key(req: KeyReq):
    if not req.api_key.strip(): raise HTTPException(400, "API Key 不能为空")
    runtime.api_key = req.api_key.strip(); return {"status":"ok"}

# ===== 文件上传 =====
SUPPORTED = {".txt":"text/plain", ".md":"text/markdown", ".docx":"application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".doc":"application/msword", ".pdf":"application/pdf"}
@router.post("/upload", summary="上传文件导入知识库")
async def upload_file(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(400, "不支持的文件格式: %s。支持: TXT, MD, DOCX, DOC, PDF" % ext)
    try:
        content = await file.read()
        text = ""
        if ext == ".pdf":
            import io, pdfplumber
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                text = "\n".join([p.extract_text() or "" for p in pdf.pages])
        elif ext == ".docx":
            import io
            from docx import Document
            doc = Document(io.BytesIO(content))
            text = "\n".join([p.text for p in doc.paragraphs])
        else:  # txt, md
            text = content.decode("utf-8", errors="replace")
        if not text or len(text.strip()) < 20:
            raise HTTPException(400, "文件内容为空或过短（<20字符）")
        slicer = DocumentSlicer(); predictor = QuestionPredictor()
        chunks = slicer.slice_document(text, source="upload:"+file.filename, title=file.filename)
        chunks = predictor.predict_batch(chunks)
        vector_store.add_chunks([c["text"] for c in chunks], [c["metadata"] for c in chunks])
        return {"status":"ok", "filename":file.filename, "chunks":len(chunks), "text_length":len(text)}
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, "文件处理失败: "+str(e)[:200])

# ===== 切片 CRUD =====
@router.get("/slices", summary="列出全部切片")
async def list_slices():
    items = vector_store.list_all()
    return {"total":len(items), "slices":items}
@router.get("/slices/{chunk_id}", summary="获取单个切片")
async def get_slice(chunk_id: str):
    s = vector_store.get_slice(chunk_id)
    if not s: raise HTTPException(404, "切片不存在")
    return s
@router.put("/slices/{chunk_id}", summary="修改切片")
async def update_slice(chunk_id: str, req: SliceUpdate):
    ok = vector_store.update_single(chunk_id, req.text, {"source":req.source,"title":req.title})
    if not ok: raise HTTPException(404, "切片不存在")
    return {"status":"ok"}
@router.delete("/slices/{chunk_id}", summary="删除单个切片")
async def delete_slice(chunk_id: str):
    if not vector_store.delete_single(chunk_id): raise HTTPException(404, "切片不存在")
    return {"status":"ok"}
@router.post("/slices", summary="手动新增切片")
async def add_slice(req: ManualSlice):
    from ..rag.embedder import embedder
    chunks = DocumentSlicer().slice_document(req.text, source=req.source, title=req.title)
    chunks = QuestionPredictor().predict_batch(chunks)
    vector_store.add_chunks([c["text"] for c in chunks], [c["metadata"] for c in chunks])
    return {"status":"ok", "chunks":len(chunks)}

# ===== 历史 =====
@router.get("/history", summary="历史记录列表")
async def history_list():
    return {"total": len(vector_store.list_history()), "items": vector_store.list_history()}
@router.delete("/history/{hist_id}", summary="删除历史记录")
async def history_delete(hist_id: str):
    if not vector_store.delete_history(hist_id): raise HTTPException(404, "记录不存在")
    return {"status":"ok"}

# ===== 知识库 =====
@router.get("/knowledge", summary="浏览知识库")
async def knowledge():
    r = vector_store._collection.get(include=["documents","metadatas"])
    if not r["ids"]: return {"total":0,"laws":[]}
    laws = {}
    for i, did in enumerate(r["ids"]):
        m = r["metadatas"][i] or {}
        src = m.get("source", m.get("title","未分类"))
        if src not in laws: laws[src] = {"chunks":[],"title":m.get("title",src)}
        laws[src]["chunks"].append({"text":r["documents"][i][:200],"article":m.get("article",""),
            "predicted_questions":[q.strip() for q in m.get("predicted_questions","").split("||") if q.strip()]})
    grouped = [{"source":k,"title":v["title"],"chunk_count":len(v["chunks"]),
                "sample":v["chunks"][0]["text"][:150] if v["chunks"] else "",
                "predicted_questions":v["chunks"][0]["predicted_questions"][:3] if v["chunks"] else []} for k,v in laws.items()]
    return {"total":len(r["ids"]),"laws":grouped}

# ===== RAG =====
@router.post("/query", summary="RAG 智能问答")
async def query(req: QueryReq):
    if not llm.is_available(): raise HTTPException(400, "请先配置 API Key")
    try: return retriever.full_pipeline(req.query)
    except Exception as e: logger.error("查询异常: %s\n%s", e, traceback.format_exc()); raise HTTPException(500, str(e)[:200])

@router.post("/fetch-and-ingest", summary="联网抓取并入库")
async def fetch_ingest(req: FetchReq):
    from ..pipeline.fetcher import LegalTextFetcher
    f = LegalTextFetcher(); t = f.fetch(req.url)
    if not t: raise HTTPException(404, "抓取失败")
    f.fetch_and_save(req.name, req.url); f.close()
    slicer = DocumentSlicer(); predictor = QuestionPredictor()
    chunks = slicer.slice_document(t, source=req.source, title=req.title)
    chunks = predictor.predict_batch(chunks)
    vector_store.add_chunks([c["text"] for c in chunks], [c["metadata"] for c in chunks])
    return {"status":"ok","chunks_count":len(chunks),"source":req.source,"title":req.title}

@router.post("/ingest", summary="直接入库")
async def ingest(req: IngestReq):
    slicer = DocumentSlicer(); predictor = QuestionPredictor()
    chunks = slicer.slice_document(req.text, source=req.source, title=req.title)
    chunks = predictor.predict_batch(chunks)
    vector_store.add_chunks([c["text"] for c in chunks], [c["metadata"] for c in chunks])
    return {"status":"ok","chunks_count":len(chunks)}

@router.get("/stats", summary="向量库统计")
async def stats():
    return {"total_chunks":vector_store.count(),"collection":settings.COLLECTION_NAME}
@router.delete("/source/{source:path}", summary="删除指定来源")
async def del_source(source: str):
    return {"status":"ok","deleted":vector_store.delete_by_source(source)}