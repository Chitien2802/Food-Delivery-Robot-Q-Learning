@echo off
setlocal
cd /d "%~dp0"
call conda activate restaurant-rl
if errorlevel 1 exit /b 1
python -m restaurant_delivery.demo %*
