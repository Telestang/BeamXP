@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "envdir=.venv"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "envdir=%VIRTUAL_ENV%"
set "interpreter=%envdir%\Scripts\python.exe"
set "installed=%envdir%\beamxp-requirements.txt"
if exist "%interpreter%" goto dependencies

echo Setting up Python for BeamXP...
for %%P in ("py -3.11" "py -3" "python") do (
    %%~P -c "import sys, tkinter; sys.exit(sys.version_info < (3, 11) or sys.maxsize <= 2**32)" >nul 2>&1
    if not errorlevel 1 (
        %%~P -m venv "%envdir%"
        if errorlevel 1 goto failed
        goto dependencies
    )
)
echo Install 64-bit Python 3.11 or newer with Tcl/Tk and pip, then run this file again.
goto failed

:dependencies
if exist "%installed%" (
    fc /b "requirements.txt" "%installed%" >nul 2>&1
    if not errorlevel 1 goto launch
)
"%interpreter%" -c "import sys, tkinter; sys.exit(sys.version_info < (3, 11) or sys.maxsize <= 2**32)"
if errorlevel 1 (
    echo The selected Python environment needs 64-bit Python 3.11 or newer with Tcl/Tk.
    goto failed
)
echo Installing BeamXP dependencies. The first setup can take several minutes.
"%interpreter%" -m pip install -r "requirements.txt"
if errorlevel 1 goto failed
copy /y /b "requirements.txt" "%installed%" >nul
if errorlevel 1 goto failed

:launch
"%interpreter%" -m beamxp.hand_drive_tool %*
set "status=%errorlevel%"
if "%status%"=="0" goto done
goto show_error

:failed
set "status=1"
:show_error
if "%~1"=="" pause

:done
popd
exit /b %status%
