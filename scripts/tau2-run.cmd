@echo off
rem Run tau2-bench (retail domain) against a local Qwen4 server started with qwen4-server.cmd.
rem Usage: tau2-run.cmd NUM_TASKS SAVE_NAME [extra tau2 args]
rem   e.g. tau2-run.cmd 10 baseline-10
rem Set TAU2_DIR to your tau2-bench checkout (default: ..\tau2-bench next to this repo).
rem Agent reasons with effort "high"; the user simulator runs without reasoning.
rem COMMUNICATE is scored by substring match, so no paid LLM judge is needed.
if "%TAU2_DIR%"=="" set TAU2_DIR=%~dp0..\..\tau2-bench
set OPENAI_API_KEY=local
set OPENAI_BASE_URL=http://127.0.0.1:9931/v1
set PYTHONIOENCODING=utf-8
cd /d "%TAU2_DIR%"
.venv\Scripts\python.exe "%~dp0tau2_cli.py" run --benchmark none --domain retail --num-tasks %1 ^
  --agent-llm openai/qwen4-35b-a3b --agent-llm-args "{\"temperature\":1.0,\"top_p\":0.95,\"reasoning_effort\":\"high\"}" ^
  --user-llm openai/qwen4-35b-a3b --user-llm-args "{\"temperature\":0.7,\"top_p\":0.8,\"reasoning_effort\":\"off\"}" ^
  --communicate-scorer substring --max-concurrency 1 --log-level WARNING --save-to %2 %3 %4 %5 %6 %7 %8 %9
