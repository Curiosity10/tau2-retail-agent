# tau2-retail-agent

A customer-support agent for the **retail** domain of [τ²-bench](https://github.com/sierra-research/tau2-bench) (Sierra Research), evaluated end to end on a **local open-weight model**, with no paid API keys.

The project follows a simple eval loop:

1. **Baseline:** measure the stock tau2-bench agent on a fixed task set. ✅
2. **Error analysis:** read the failed trajectories and categorize the failures (open coding).
3. **Own agent:** build an agent that targets those failure modes and compare it with the baseline on the same tasks.

> Status: work in progress. Only the baseline is done so far.

## Results

| Run | Agent | Tasks | Task success (pass^1) | DB match | Read actions | Write actions | Wall time |
|---|---|---|---|---|---|---|---|
| [baseline-10](results/baseline-10/) (2026-12-18) | stock tau2-bench agent | retail 0-9 | **80%** (8/10) | 8/10 | 61/64 | 8/11 | 10 min |

Per-task results for `baseline-10`:

| Task | Reward | DB match | Expected actions matched | Duration, s |
|---|---|---|---|---|
| 0 | 1 | ✓ | 5/5 | 92 |
| 1 | 1 | ✓ | 5/5 | 52 |
| 2 | 1 | ✓ | 9/11 | 37 |
| 3 | 1 | ✓ | 11/12 | 39 |
| 4 | 1 | ✓ | 12/13 | 56 |
| 5 | 1 | ✓ | 5/5 | 76 |
| 6 | 0 | ✗ | 5/6 | 42 |
| 7 | 0 | ✗ | 5/6 | 51 |
| 8 | 1 | ✓ | 6/6 | 59 |
| 9 | 1 | ✓ | 6/6 | 55 |

Notes:

- These are my own runs on a 10-task subset, not leaderboard submissions. With a single trial, 10 tasks give a rough number: one task = 10 points.
- A task's reward is 0 or 1. It is 1 when the final database state matches the expected one and the agent told the user everything it had to (`DB × COMMUNICATE`).
- COMMUNICATE is scored with `--communicate-scorer substring` instead of an LLM judge, so the whole run stays local.
- The full trajectories are in `results/<run>/results.json`. Open them with `tau2 view --file <path>`.

## Setup

| Part | What I use |
|---|---|
| Benchmark | tau2-bench at commit `ac0d50e8`, domain `retail` |
| Model | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE, ~3B active), [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_XL`. The same model plays the agent and the user simulator |
| Server | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (CUDA build 13360), OpenAI-compatible API on `127.0.0.1:9931` |
| Hardware | RTX 5070 Ti 16 GB, 32 GB RAM. MoE experts stay in RAM with a 10 GB hot-expert cache on the GPU, plus MTP speculative decoding: about 90-110 tok/s generation |

### Run it

1. Install tau2-bench next to this repo (see its README; it uses `uv sync`).
2. Download the GGUF and adjust the model path in `scripts/qwen4-server.cmd`.
3. Start the model server and keep it running:

   ```bat
   scripts\qwen4-server.cmd
   ```

4. In a second terminal, run the tasks (set `TAU2_DIR` if tau2-bench is not in `..\tau2-bench`):

   ```bat
   scripts\tau2-run.cmd 10 baseline-10
   ```

> [!TIP]
> If generation drops to ~10 tok/s, the model has spilled out of the GPU's memory. Close other GPU apps first: on a 16 GB card even a small embedding server is enough to cause it.

## Roadmap

- [x] Local model server and a reproducible run script
- [x] Baseline on 10 retail tasks
- [ ] Error analysis of the failed tasks
- [ ] Own agent, run on the same tasks, compared with the baseline
- [ ] Serve the agent behind an API with logging, latency and cost per request

## License and attribution

My code in this repo is under the [MIT License](LICENSE).

τ²-bench is © 2025 Sierra Research, MIT License: https://github.com/sierra-research/tau2-bench. The result files in `results/` are its output on its synthetic retail data. Paper: [arXiv:2506.07982](https://arxiv.org/abs/2506.07982).
