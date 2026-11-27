@echo off
cd /d "%~dp0"
echo Starting Brahmi Reader...  Collect: http://127.0.0.1:5000/collect   Recognize: http://127.0.0.1:5000/recognize
start "" http://127.0.0.1:5000/collect
python app.py
pause
