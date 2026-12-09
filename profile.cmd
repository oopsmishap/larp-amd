@echo off
setlocal
rem Testing / profiling launch script for Larp.
rem Keeps caller-provided LARP_* env vars (passes -KeepEnv to bin\launch.ps1)
rem and enables LARP_CARD_TIMES=1 + per-present frame time CSV capture.
rem
rem Usage:
rem   profile.cmd [optional-tag] [extra launch.ps1 args, e.g. -SeriesS -Intro]
rem
rem Any LARP_* env var set before calling profile.cmd (e.g. LARP_GPU_TIMING=1,
rem LARP_VRAM_TRACE=1, LARP_EXTRA_HOOKS=fp) is preserved instead of wiped.

set "TAG=profile"
if not "%~1"=="" (
    echo %~1 | findstr /B /C:"-" >nul
    if errorlevel 1 (
        set "TAG=%~1"
        shift
    )
)

if not defined LARP_UPSCALER set "LARP_UPSCALER=off"
if not defined LARP_NATIVE_TEMPORAL_SCALE set "LARP_NATIVE_TEMPORAL_SCALE=1"
if not defined LARP_CORES set "LARP_CORES=fast"
if not defined LARP_DEFER_LISTS set "LARP_DEFER_LISTS=1"
rem 5 = the title's own recording-thread count, which leaves its async compute on.
rem 8 = the layer's extra threads, which turns the title's async compute off
rem (set it before calling: set LARP_SUBRENDER_WORKERS=8).
if not defined LARP_SUBRENDER_WORKERS set "LARP_SUBRENDER_WORKERS=5"
rem LARP_FAST_LEGACY_MUL stays off: plain IEEE fmul turns 0*inf and 0*NaN into
rem NaN where the console's v_mul_legacy_f32 gives +0, which shows as sparkle.
if not defined LARP_FAST_LEGACY_MUL set "LARP_FAST_LEGACY_MUL=0"
if not defined LARP_SWAP_BUFFERS set "LARP_SWAP_BUFFERS=4"
if not defined LARP_XESS_FG set "LARP_XESS_FG=0"
if not defined LARP_FSR_FG_PROXY set "LARP_FSR_FG_PROXY=0"
if not defined LARP_ANTILAG2 set "LARP_ANTILAG2=0"
if not defined LARP_FRAME_GENERATION set "LARP_FRAME_GENERATION=off"
if not defined LARP_CARD_TIMES set "LARP_CARD_TIMES=1"
if not defined LARP_MEM_LINE set "LARP_MEM_LINE=1"
rem The ray-tracing build mix at info, every report: bottom-level builds and updates,
rem top-level builds with their instance counts, the instance table's remakes, the
rem structures alive and their memory.
if not defined LARP_RT_REPORT set "LARP_RT_REPORT=1"
if not defined RUST_FRAME_TIMES set "RUST_FRAME_TIMES=%~dp0logs\frametimes-%TAG%.csv"
if exist "%RUST_FRAME_TIMES%" del /q "%RUST_FRAME_TIMES%"
echo [profile] Native 1.0x (upscaler off): LARP_UPSCALER=%LARP_UPSCALER% LARP_NATIVE_TEMPORAL_SCALE=%LARP_NATIVE_TEMPORAL_SCALE%
echo [profile] CPU/Lists/Async/Shader: LARP_CORES=%LARP_CORES% LARP_DEFER_LISTS=%LARP_DEFER_LISTS% LARP_SUBRENDER_WORKERS=%LARP_SUBRENDER_WORKERS% LARP_FAST_LEGACY_MUL=%LARP_FAST_LEGACY_MUL% LARP_SWAP_BUFFERS=%LARP_SWAP_BUFFERS%
echo [profile] Frame gen + Anti-Lag 2 off: LARP_XESS_FG=%LARP_XESS_FG% LARP_FSR_FG_PROXY=%LARP_FSR_FG_PROXY% LARP_FRAME_GENERATION=%LARP_FRAME_GENERATION% LARP_ANTILAG2=%LARP_ANTILAG2%
echo [profile] Profiling: LARP_CARD_TIMES=%LARP_CARD_TIMES% LARP_MEM_LINE=%LARP_MEM_LINE% LARP_RT_REPORT=%LARP_RT_REPORT% RUST_FRAME_TIMES=%RUST_FRAME_TIMES%

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bin\launch.ps1" -KeepEnv %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%ERRORLEVEL%"

if exist "%RUST_FRAME_TIMES%" (
    if exist "H:\projects\larp-amd\frametimes_summary.py" (
        echo.
        echo [profile] Frame time summary (%RUST_FRAME_TIMES%):
        python "H:\projects\larp-amd\frametimes_summary.py" "%RUST_FRAME_TIMES%"
    )
)

pause
exit /b %RC%
