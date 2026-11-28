@echo off
setlocal
set "SOVITSKIT_NODE=%~dp0..\node\node.exe"
if not exist "%SOVITSKIT_NODE%" set "SOVITSKIT_NODE=node"
"%SOVITSKIT_NODE%" "%~dp0kit.mjs" verify %*
exit /b %errorlevel%
