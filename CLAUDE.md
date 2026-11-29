# Cost-Aware Contract Intelligence: notes for coding agents

LEDGAR contract clause classification (100 classes). A fine-tuned DeBERTa-v3-base
encoder, served as ONNX FP32 on CPU, compared with a QLoRA fine-tuned
Qwen2.5-1.5B-Instruct and with zero-shot Claude Sonnet 5 / Haiku 4.5. The served system is
the encoder alone with a `needs_review` flag; escalation to Claude was measured, did not
help, and was removed. See README.md and REPORT.md.

## Layout

    src/data.py          loading (pinned Hub revision), split guards, labels, manifests, prompts, schema
    src/llm.py           Batch API client, response cache, usage and cost, spend ledger
    src/evaluation.py    metrics, bootstrap, McNemar, routing signals, calibration, local cost model
    src/service.py       FastAPI app, ONNX encoder, startup canary; demo page in src/static/
    training/            Kaggle GPU scripts: train_deberta.py, train_qlora.py
    scripts/             evaluate.py (local, no API), run_llm_baseline.py (spends money)
    tests/               test_core.py, test_service.py
    configs/             costs.yaml, serve.yaml, manifests, prompts, labels, router thresholds, canary rows
    results/             committed summaries and the spend ledger

## Facts to respect

- Dataset `coastalcph/lex_glue`, config `ledgar`, chronological split (train 2016-2017,
  dev 2018, test 2019). Never reshuffle across splits. Macro-F1 is the primary metric.
- Thresholds are calibrated on `dev_2000` only; models are selected on
  `train_holdout_3000`; `test_3000` is for reporting only.
- Local machine is an Apple Silicon Mac without CUDA. bitsandbytes and QLoRA training run
  only on Kaggle GPUs.
- transformers is pinned to 5.0.0 for local evaluation (it reproduces the published
  scores) and to 4.57.6 in the Dockerfile and on Kaggle. The two tokenize some clauses
  differently; do not change either pin without re-scoring.
- Claude token counts and costs are per model. Cost uses the separate usage fields
  (uncached input, cache write, cache read, output); a missing field is an error.
- Batch results are joined on `custom_id`, never on position.

## Rules

1. Never edit files in `results/`. `results/spend_ledger.jsonl` is append-only and tracked.
2. Never change the bytes of hashed inputs: `configs/labels.json`, `configs/manifests/*`,
   `configs/prompts/*.txt`, `configs/canary_200.json`, `configs/router_threshold_*.json`,
   `configs/costs.yaml`, `configs/demo_facts.json`.
3. Keep `configs/` paths, `models/` paths and the `TIER0_MODEL_DIR` variable unchanged.
4. No training, Kaggle runs, Claude API calls or redeploys unless the user asks.
   Spending scripts must print an estimate, require `--confirm`, and refuse to pass
   `budget.hard_stop_usd` in `configs/costs.yaml`.
5. All prices come from `configs/costs.yaml`.
6. Report results as mean ± sd over seeds where several seeds exist, and say "one seed"
   where only one exists. Keep failed and rejected experiments in REPORT.md.
7. Write in plain, calm English. No hype.
8. Ignore patterns are anchored (`/data/`, not `data/`).
