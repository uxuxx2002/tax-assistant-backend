@echo off
echo ========================================
echo   税务助手 RAG API 启动脚本
echo ========================================
echo.

cd /d "%~dp0"

echo 1. 检查环境变量...
if "%DEEPSEEK_API_KEY%"=="" (
    if exist .env (
        echo    发现 .env 文件
    ) else (
        echo    [警告] DEEPSEEK_API_KEY 未设置
        echo    请复制 .env.example 为 .env 并填入 API Key
    )
)

echo 2. 启动 FastAPI 服务...
echo    地址: http://0.0.0.0:8000
echo    文档: http://localhost:8000/docs
echo.
echo 按 Ctrl+C 停止服务
echo ========================================
echo.

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload