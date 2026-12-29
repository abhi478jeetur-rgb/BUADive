@echo off
rem BUA Dive ko bina setup EXE banaye chalao. Double-click karna kaafi hai.
rem Pehli baar compile me kuchh minute lagenge, uske baad jaldi khulega.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-dev.ps1" %*
if errorlevel 1 pause
