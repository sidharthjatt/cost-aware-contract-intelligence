# Cost-Aware Contract Intelligence

Contract clause classification on LEDGAR: a fine-tuned encoder compared with a QLoRA
fine-tuned small LLM and with zero-shot Claude, on macro-F1 and on cost per clause.

This project was previously called Reasonable Doubt; the model repository, the Cloud Run
service and older links still use that name.

## Problem and data

Given one provision from a commercial contract, predict which of 100 clause types it is
(for example *Governing Laws*, *Indemnifications*, *Notices*). The data is LEDGAR from
LexGLUE (`coastalcph/lex_glue`, config `ledgar`, pinned to Hub revision `c23fdff1`):
about 80,000 provisions from SEC EDGAR filings. The split is chronological: train
2016-2017 (60k), dev 2018 (10k), test 2019 (10k). The classes are heavily imbalanced,
so the main metric is macro-F1, with accuracy reported alongside.

Evaluation uses fixed, hashed row sets in `configs/manifests/`: `test_3000` (reporting),
`dev_2000` (router threshold only) and `train_holdout_3000` (checkpoint selection).

## Pipeline

1. **Data.** Load LEDGAR at the pinned revision, keep the chronological split, and verify
   the frozen manifests by sha256 (`src/data.py`).
2. **Encoder.** Fine-tune `microsoft/deberta-v3-base` on Kaggle, 10 epochs, 3 seeds, best
   epoch chosen on `train_holdout_3000`; export to ONNX (`training/train_deberta.py`).
3. **Small LLM.** QLoRA fine-tune Qwen2.5-1.5B-Instruct to generate the label string
   (`training/train_qlora.py`). One seed was run.
4. **LLM baseline.** Claude Sonnet 5 and Haiku 4.5, zero-shot, through the Batch API with
   prompt caching; JSON output validated with Pydantic (`scripts/run_llm_baseline.py`).
5. **Evaluation.** Score each model on `test_3000`; calibrate the encoder's confidence
   threshold on `dev_2000` only (`scripts/evaluate.py`).
6. **Statistics.** Paired bootstrap confidence intervals and an exact McNemar test for the
   question "does sending low-confidence clauses to Claude help?" (`src/evaluation.py`).
7. **Results.** Small JSON files in `results/` back every number in REPORT.md.

## Main results (`test_3000`, 3,000 clauses)

| Model | macro-F1 | accuracy | USD per 1,000 clauses |
|---|---|---|---|
| DeBERTa-v3-base, ONNX FP32 (served; 1 seed) | **0.8091** | 0.8733 | 0.00088 (estimate, see below) |
| Same architecture, ONNX INT8, mean of 3 seeds | 0.7987 ± 0.0070 | | |
| Qwen2.5-1.5B QLoRA (1 seed) | 0.7254 | | |
| Claude Sonnet 5, zero-shot | 0.6148 | 0.7487 | 0.43610 (measured) |
| Claude Haiku 4.5, zero-shot | 0.5728 | 0.7210 | 0.52642 (measured) |

The published 0.8091 evaluation used transformers 5.0.0; the served model, which uses the
training tokenizer (transformers 4.57.6), scores 0.8115 macro-F1 and 0.8740 accuracy on the
same 3,000 rows.

The fine-tuned encoder beats zero-shot Sonnet 5 and Haiku 4.5 on this task. Sending its
lowest-confidence 4% of clauses to Sonnet 5 did not improve macro-F1 (+0.0008, 95% CI
[-0.0060, +0.0072]), so the service uses the encoder alone and marks those clauses
`needs_review`. REPORT.md explains the tokenizer difference, the limitations, and five
bugs found on the way.

The API costs are real spend from the Batch API runs (`results/spend_ledger.jsonl`). The
local figure is an estimate: the Mac's price spread over its projected lifetime requests,
plus measured chip power at an **assumed** electricity price of $0.0847/kWh.

## Run it

Local evaluation and serving (Mac, CPU):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]" && pytest -q
```

```bash
python -c "from huggingface_hub import snapshot_download as d; d('sidharthjatt/reasonable-doubt-deberta-ledgar', local_dir='models/onnx_ce10ep_1_fp32')"
```

```bash
python scripts/evaluate.py score --model-dir models/onnx_ce10ep_1_fp32 --precision fp32 --seed 1 --out /tmp/score.json
```

```bash
uvicorn src.service:create_app --factory --port 8000
```

Or with Docker (the model is mounted, not baked in):

```bash
docker build -t cost-aware-contract-intelligence:local . && docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" cost-aware-contract-intelligence:local
```

The service answers `POST /classify` with `{"text": "..."}`, plus `/health` and a demo
page at `/`. It returns 503 until a 200-row startup check passes (about 2.5 minutes in
Docker on a Mac). A deployed copy runs on Cloud Run:
<https://reasonable-doubt-111680840326.asia-south1.run.app> (it scales to zero, so the
first request waits for that startup check).

Training runs on Kaggle with a GPU. Each file in `training/` starts with the exact
`pip install` line to run in a first cell, then restart the kernel and run the file in a
second cell. Set `RD_SMOKE=1` first for a two-minute check of the environment.

## Repository layout

```
src/data.py            LEDGAR loading, split guards, labels, manifests, prompts, output schema
src/llm.py             Batch API client, response cache, usage and cost, spend ledger
src/evaluation.py      metrics, bootstrap, McNemar, routing signals, calibration, cost model
src/service.py         FastAPI app, ONNX encoder, startup canary  (src/static/index.html: demo page)
training/              Kaggle training scripts (DeBERTa, QLoRA)
scripts/               evaluate.py (local, no API) and run_llm_baseline.py (spends money, needs --confirm)
tests/                 pytest suite
configs/               prices (costs.yaml), service config, frozen manifests, prompts, router threshold
results/               committed result summaries and the append-only spend ledger
docs/figures/          report figures
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Model weights on the
[Hugging Face Hub](https://huggingface.co/sidharthjatt/reasonable-doubt-deberta-ledgar)
(`model.onnx` sha256 `e70fb095…0200`): CC-BY-4.0, because they derive from LEDGAR (CC-BY-4.0)
and `microsoft/deberta-v3-base` (MIT). Research project; not legal advice.
