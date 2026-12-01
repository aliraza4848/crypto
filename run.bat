@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8765
:loop
python scanner.py
echo Scanner ruk gaya, 15 second mein dobara chalega. Band karne ke liye window band karein.
timeout /t 15
goto loop
