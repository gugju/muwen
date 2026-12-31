@echo off
rem ============================================================
rem  Visual Data Annotation and Model Training and Deployment - launcher
rem  Check customer-provided environment; never auto-install packages
rem  NOTE: keep this file ASCII-only. cmd.exe parses .bat in the
rem  system codepage (GBK); UTF-8 Chinese comments corrupt parsing.
rem ============================================================
setlocal
where pwsh.exe >nul 2>nul
if errorlevel 1 (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_tool.ps1"
) else (
    pwsh.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_tool.ps1"
)
exit /b %errorlevel%
