@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ========================================
echo PDF Assistant - Windows Setup
echo ========================================

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Failed to create .venv.
    echo Install Python 3.10 or newer and run setup.bat again.
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to upgrade Python packaging tools.
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install -e ".[all]"
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Package installation failed.
    echo Review the output above and run setup.bat again.
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
    ) else (
        type nul > ".env"
    )
)

findstr /R /C:"^OPENAI_API_KEY=." ".env" >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    set /p OPENAI_API_KEY="Enter OPENAI_API_KEY (press Enter to configure later): "
    if defined OPENAI_API_KEY (
        findstr /R /C:"^OPENAI_API_KEY=" ".env" >nul 2>nul
        if %ERRORLEVEL% EQU 0 (
            powershell -NoProfile -Command "$p='.env'; $lines=Get-Content -LiteralPath $p; $key=$env:OPENAI_API_KEY; $lines=foreach($line in $lines){ if($line -match '^OPENAI_API_KEY='){ 'OPENAI_API_KEY='+$key } else { $line } }; Set-Content -LiteralPath $p -Value $lines"
            if %ERRORLEVEL% NEQ 0 (
                echo WARNING: OPENAI_API_KEY could not be written to .env.
            )
        ) else (
            >> ".env" echo OPENAI_API_KEY=%OPENAI_API_KEY%
        )
    )
)

echo.
echo Setup complete.
echo Launch the application with: start.bat
echo Inspect configuration with: .venv\Scripts\python.exe -m pdf_assistant.cli info
echo.

endlocal
