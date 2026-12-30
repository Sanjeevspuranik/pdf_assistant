@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The .venv environment is missing.
    echo Running setup.bat...
    call "%~dp0setup.bat"
    if %ERRORLEVEL% NEQ 0 (
        exit /b %ERRORLEVEL%
    )
)

".venv\Scripts\python.exe" -c "import dotenv, streamlit, langchain_core, langgraph, pymupdf, pdfplumber, transformers, langchain_chroma" >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Required packages are missing or the environment is incomplete.
    echo Run setup.bat to repair the environment.
    exit /b 1
)

if not exist ".env" (
    echo WARNING: .env was not found. Run setup.bat or copy .env.example to .env.
)

echo Starting PDF Assistant...
".venv\Scripts\python.exe" -m pdf_assistant.cli ui %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo PDF Assistant stopped with exit code %EXIT_CODE%.
)

exit /b %EXIT_CODE%
