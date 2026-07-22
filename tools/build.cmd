@echo off
REM Configure + build with MSVC (via vcvars) and the CMake/Ninja bundled with
REM Visual Studio Build Tools 2022. Usage: tools\build.cmd [Debug|Release] [ASAN]
setlocal
set VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe

set CFG=%1
if "%CFG%"=="" set CFG=Release

set ASAN=OFF
if /I "%2"=="ASAN" set ASAN=ON

set ROOT=%~dp0..
set BUILD=%ROOT%\build\%CFG%
if "%ASAN%"=="ON" set BUILD=%ROOT%\build\%CFG%-asan

"%CMAKE%" -S "%ROOT%" -B "%BUILD%" -G Ninja ^
  -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
  -DCMAKE_BUILD_TYPE=%CFG% -DENABLE_ASAN=%ASAN% || exit /b 1
"%CMAKE%" --build "%BUILD%" || exit /b 1
echo BUILD_OK %BUILD%
