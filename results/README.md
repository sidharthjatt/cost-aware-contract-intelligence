# results/

Committed outputs of the experiments described in REPORT.md. The files are written once
and not edited afterwards; this note only says what each group is.

- `bench_*`: raw throughput, latency and energy runs (usually three runs per model
  build). The FP32 figures in `configs/costs.yaml` come from these.
- `tier0_ce_seed*`: DeBERTa-v3-base scores per seed, as written by the training script
  (run on Kaggle GPUs).
- `fp32_local_*`, `int8_local_*`: the same models re-scored locally per seed, as ONNX FP32
  or INT8. `isa_matrix.json` compares INT8 and FP32 across CPU types.
- `tier0_extra_metrics.json`: further metrics for the served FP32 model on `test_3000`.
- `tier1_seed1.json`: the QLoRA Qwen2.5-1.5B-Instruct baseline (one seed).
- `stage1_scored_test3000.json`, `c2_c4.json`: zero-shot and few-shot Claude results.
- `e5_*`, `e6_*`, `served_config_escalation.json`: routing signals and the escalation
  experiments, which did not improve macro-F1.
- `ood_probe.json`: twenty non-contract paragraphs sent to the served model.
- `cost_per_1k.json`: cost per 1,000 clauses, local and API.
- `spend_ledger.jsonl`: every Claude API charge, one row per call. Append-only.
