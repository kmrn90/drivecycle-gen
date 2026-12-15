@echo off
rem Double-click to start DriveCycle Studio on Windows. The first start installs it into .venv in this folder.
rem Closing the browser window stops it.
setlocal
title DriveCycle Studio
cd /d "%~dp0"
set "PATH=%PATH%;%USERPROFILE%\.local\bin"
set "PY=.venv\Scripts\python.exe"
set "STAMP=.venv\installed-from"
set "WANT=%TEMP%\drivecycle-gen-%RANDOM%%RANDOM%.txt"
set "SUPPORTED=import sys; sys.exit(sys.version_info < (3, 12))"

rem Set up again if the dependencies changed or the folder was moved
(cd & type pyproject.toml) > "%WANT%"
"%PY%" -c "" >nul 2>&1 || goto setup
fc /b "%WANT%" "%STAMP%" >nul 2>&1 && goto run

:setup
echo Setting up DriveCycle Studio. This happens once and takes a minute or two.
rem Skip package versions published in the last 7 days: a hijacked release is usually caught by then
for /f %%d in ('powershell -NoProfile -Command "(Get-Date).AddDays(-7).ToString('yyyy-MM-dd')"') do set "WEEK_AGO=%%d"
if not defined UV_EXCLUDE_NEWER if defined WEEK_AGO set "UV_EXCLUDE_NEWER=%WEEK_AGO%"
if not defined PIP_UPLOADED_PRIOR_TO if defined WEEK_AGO set "PIP_UPLOADED_PRIOR_TO=%WEEK_AGO%"
set "HAVE_UV="
where uv >nul 2>&1 && set "HAVE_UV=1"
"%PY%" -c "%SUPPORTED%" >nul 2>&1 && goto install
if exist .venv rmdir /s /q .venv
if defined HAVE_UV (
  uv venv --python ">=3.12" .venv || goto failed
  goto install
)
set "BASE="
py -3 -c "%SUPPORTED%" >nul 2>&1 && set "BASE=py -3"
if not defined BASE python -c "%SUPPORTED%" >nul 2>&1 && set "BASE=python"
if not defined BASE (
  echo DriveCycle Studio needs Python 3.12 or newer: https://www.python.org/downloads/
  goto failed
)
%BASE% -m venv .venv || goto failed

:install
if defined HAVE_UV (
  uv pip install --python "%PY%" -e . || goto failed
) else (
  "%PY%" -m pip --version >nul 2>&1 || "%PY%" -m ensurepip
  "%PY%" -m pip install -e . || goto failed
)
copy /y "%WANT%" "%STAMP%" >nul

:run
del "%WANT%" >nul 2>&1
"%PY%" -m drivecycle_gen.cli ui --app %* || goto failed
exit /b 0

:failed
del "%WANT%" >nul 2>&1
echo.
echo DriveCycle Studio could not run. The messages above say why.
pause
exit /b 1
