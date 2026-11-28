@echo off
cd /d "%~dp0"
if exist "%~dp0local_env.cmd" call "%~dp0local_env.cmd"
if not defined AVATAR_PYTHON set "AVATAR_PYTHON=python"
"%AVATAR_PYTHON%" start_avatar_demo.py
if errorlevel 1 pause
