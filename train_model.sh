@echo off
REM Training Script for AI Music Generator
REM Usage: train_model.sh [style] [epochs]

set STYLE=%1
if "%STYLE%"=="" set STYLE=all

set EPOCHS=%2
if "%EPOCHS%"=="" set EPOCHS=50

echo =========================================
echo   AI Music Generator - Training
echo   Style: %STYLE%
echo   Epochs: %EPOCHS%
echo =========================================

python -m src.train --style %STYLE% --epochs %EPOCHS%

if %ERRORLEVEL% EQU 0 (
    echo Training completed successfully!
) else (
    echo Training failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)
