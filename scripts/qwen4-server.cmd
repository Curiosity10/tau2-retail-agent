@echo off
rem Qwen4-35B-A3B UD-Q4_K_XL on RTX 5070 Ti 16 GB + 32 GB RAM (tuned 2026-12-16)
rem Experts in RAM, 10 GB hot-expert cache on GPU, MTP depth 3, KV q8_0, 64K context.
rem Measured: generation ~85-105 tok/s, prompt ~650 tok/s. API: http://127.0.0.1:9931/v1
"C:\llama\cuda\llama-server.exe" ^
  -m "C:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ^
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU ^
  --cpu-moe --moe-cache-mib 10200 ^
  --spec-type draft-mtp --spec-draft-n-max 3 ^
  -c 65536 -np 1 -ctk q8_0 -ctv q8_0 -fa on --jinja ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --host 127.0.0.1 --port 9931 %*
