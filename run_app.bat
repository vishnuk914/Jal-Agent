@echo off
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
echo Starting the app... open http://localhost:8501 when you see "Local URL"
python -m streamlit run app.py --server.headless true --server.port 8501
pause
