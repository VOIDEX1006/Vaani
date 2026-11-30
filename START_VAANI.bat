@echo off
title Vaani Launcher
cd /d "%~dp0"
echo Starting Vaani server...
start "1 - VAANI SERVER (keep open)" cmd /k python -m uvicorn main:app --host 0.0.0.0 --port 8000
timeout /t 5 /nobreak >nul
echo Starting phone link...
start "2 - VAANI PHONE LINK (keep open)" cmd /k cloudflared tunnel --protocol http2 --url http://localhost:8000
echo.
echo Done. Two windows opened.
echo In window 2, copy the https://....trycloudflare.com link and open it on your phone in Chrome.
echo Laptop test: http://localhost:8000
timeout /t 8 >nul
