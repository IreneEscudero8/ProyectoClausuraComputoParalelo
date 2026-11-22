@echo off
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0paso1.ps1"
echo.
echo Listo. Puedes cerrar esta ventana.
pause
