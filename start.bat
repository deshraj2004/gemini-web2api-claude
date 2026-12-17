@echo off
chcp 65001 >nul
title gemini-web2api v1.4.1-claude-v8
cd /d "%~dp0"

if not exist "gemini-web2api.exe" (
    echo [ERROR] gemini-web2api.exe is folder me nahi mili!
    pause
    exit /b 1
)

if not exist "config.json" (
    if exist "config.example.json" (
        copy /y "config.example.json" "config.json" >nul
        echo [INFO] config.example.json se nayi config.json bana di gayi hai.
        echo [INFO] Kripya apni cookie file ya AI Studio API key config.json me set karein.
    )
)

tasklist /FI "IMAGENAME eq gemini-web2api.exe" 2>nul | find /I "gemini-web2api.exe" >nul
if %errorlevel%==0 (
    echo [WARN] gemini-web2api.exe pehle se chal raha hai!
    echo Ek sath do instances chalane se RotateCookies 429 error aa sakta hai.
    choice /C YN /M "Purane server ko band karke naya start karein"
    if errorlevel 2 exit /b 0
    taskkill /F /IM gemini-web2api.exe >nul 2>&1
    timeout /t 1 /nobreak >nul
)

echo Starting gemini-web2api server on http://127.0.0.1:8081 ...
echo Server band karne ke liye Ctrl+C dabayein.
echo.
gemini-web2api.exe -config config.json
echo.
echo Server band ho gaya hai.
pause
