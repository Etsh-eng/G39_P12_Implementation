@echo off
title Automated Faculty Timetable Scheduling System

cd /d "%~dp0"

echo ==========================================
echo   Automated Faculty Timetable Scheduling
echo ==========================================
echo.
echo Project directory:
cd
echo.
echo Starting application...
echo.

python -m src.main

echo.
echo ==========================================
echo Application has stopped.
echo ==========================================
pause