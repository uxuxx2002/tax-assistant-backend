"""税务助手 - FastAPI 服务入口"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .api.routes import router
from .config import settings, runtime
from .database.vector_store import vector_store
from .rag.llm_client import llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEMO_HTML = Path(__file__).resolve().parent.parent.parent / "demo.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("税务助手启动中...")
    logger.info("向量库切片数: %d", vector_store.count())
    if runtime.api_key:
        logger.info("DeepSeek API Key 已配置")
    else:
        logger.info("等待用户在 App 设置页配置 API Key")
    yield
    logger.info("税务助手已关闭")


app = FastAPI(
    title="税务助手 RAG API",
    description="基于 RAG 的中国税务法律智能问答系统。"
    "支持向量检索 + 联网抓取双重模式，自动增量入库。",
    version="1.0.0",
    lifespan=lifespan,
    swagger_ui_parameters={
        "displayRequestDuration": True,
        "filter": True,
        "tagsSorter": "alpha",
        "operationsSorter": "alpha",
    },
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/demo", summary="App 界面预览", description="打开手机 App 样式的交互界面")
async def demo():
    return FileResponse(DEMO_HTML, media_type="text/html; charset=utf-8")


@app.get("/", summary="服务状态", description="查看服务运行状态")
async def root():
    return {
        "service": "税务助手",
        "version": "1.0.0",
        "status": "running",
        "chunks": vector_store.count(),
        "llm_ready": llm.is_available(),
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )