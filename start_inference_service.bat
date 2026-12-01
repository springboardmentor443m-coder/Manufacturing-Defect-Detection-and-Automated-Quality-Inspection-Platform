@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m uvicorn ml.inference_service.app:app --host 0.0.0.0 --port 8001
