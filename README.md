# Cost-Aware Contract Intelligence

This project classifies contract clauses into 100 types and asks a practical question:
is a small fine-tuned model good enough, or is it worth paying for a large language model?
It compares a fine-tuned DeBERTa encoder, a QLoRA-tuned Qwen model and zero-shot Claude
on macro-F1 and on cost per clause.

The project was previously called Reasonable Doubt. The model repository, the Cloud Run
service and some older links still use that name.

## Data

The data is LEDGAR from LexGLUE (`coastalcph/lex_glue`, config `ledgar`, pinned to Hub
revision `c23fdff1`): about 80,000 provisions from SEC EDGAR filings, each labelled with
one of 100 clause types such as *Governing Laws*, *Indemnifications* or *Notices*. The
split is chronological: train 2016-2017 (60k), dev 2018 (10k), test 2019 (10k). Some
classes have thousands of training examples and others only a few dozen, so the main metric
is macro-F1, with accuracy reported alongside.

All evaluation uses fixed row sets stored with their sha256 in `configs/manifests/`:
`test_3000` for reporting, `dev_2000` for the confidence threshold only, and
`train_holdout_3000` for choosing checkpoints. Keeping these apart means the test set is
never used to make a decision.

## How it works

The encoder is `microsoft/deberta-v3-base`, fine-tuned on Kaggle for 10 epochs with three
seeds. The best epoch is chosen on the holdout split, and the model is exported to ONNX so
it runs on a CPU (`training/train_deberta.py`).

For comparison, Qwen2.5-1.5B-Instruct was fine-tuned with QLoRA to generate the label as
text (`training/train_qlora.py`, one seed), and Claude Sonnet 5 and Haiku 4.5 were run
zero-shot through the Batch API with prompt caching. Claude's JSON answers are checked
against a Pydantic schema (`scripts/run_llm_baseline.py`).

Every model is scored on the same 3,000 test clauses (`scripts/evaluate.py`). To test
whether sending the encoder's least confident clauses to Claude helps, the project uses a
paired bootstrap and an exact McNemar test on the same rows (`src/evaluation.py`). The
small JSON files in `results/` hold every number quoted here and in REPORT.md.

## Results on `test_3000`

| Model | macro-F1 | accuracy | USD per 1,000 clauses |
|---|---|---|---|
| DeBERTa-v3-base, ONNX FP32 (served, 1 seed) | 0.8091 | 0.8733 | 0.00088 (estimate) |
| Same architecture, ONNX INT8, mean of 3 seeds | 0.7987 ± 0.0070 | 0.8718 ± 0.0013 | not recorded |
| Qwen2.5-1.5B QLoRA (1 seed) | 0.7254 | 0.8313 | not measured |
| Claude Sonnet 5, zero-shot | 0.6148 | 0.7487 | 0.43610 (measured) |
| Claude Haiku 4.5, zero-shot | 0.5728 | 0.7210 | 0.52642 (measured) |

The published 0.8091 evaluation used transformers 5.0.0; the served model, which uses the
training tokenizer (transformers 4.57.6), scores 0.8115 macro-F1 and 0.8740 accuracy on the
same 3,000 rows.

The fine-tuned encoder beats zero-shot Sonnet 5 and Haiku 4.5 on this task. Sending its
lowest-confidence 4% of clauses to Sonnet 5 did not improve macro-F1 (+0.0008, 95% CI
[-0.0060, +0.0072]), so the service uses the encoder alone and marks those clauses
`needs_review` for a person to check. REPORT.md covers the tokenizer difference, the
limitations and five bugs found along the way.

The API costs are what the Batch API runs actually cost (`results/spend_ledger.jsonl`).
The local cost is an estimate: the Mac's price spread over its expected lifetime of
requests, plus measured chip power at an assumed electricity price of $0.0847/kWh.
Haiku cost more per clause than Sonnet because its 793-token prompt prefix is below
Haiku's 4,096-token cache minimum, so nothing was cached (details in REPORT.md).

## Running it

Set up a local environment and run the tests (Mac, CPU only):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]" && pytest -q
```

Download the published model:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('sidharthjatt/deberta-v3-base-ledgar', local_dir='models/onnx_ce10ep_1_fp32')"
```

Score it on the test set:

```bash
python scripts/evaluate.py score --model-dir models/onnx_ce10ep_1_fp32 --precision fp32 --seed 1 --out /tmp/score.json
```

Start the service:

```bash
uvicorn src.service:create_app --factory --port 8000
```

Or run it in Docker, with the model mounted rather than copied into the image:

```bash
docker build -t cost-aware-contract-intelligence:local . && docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" cost-aware-contract-intelligence:local
```

The Cloud Run image is built from `Dockerfile.cloudrun`, which downloads the model from the
Hub at a pinned commit and bakes it into the image.

The service takes `POST /classify` with `{"text": "..."}`, and also serves `/health` and a
demo page at `/`. On startup it checks itself on 200 fixed clauses and returns 503 until
that check passes, which takes about 2.5 minutes in Docker on a Mac. A copy runs on Cloud
Run at <https://reasonable-doubt-111680840326.asia-south1.run.app>. It scales to zero, so
the first request after a quiet period waits for the same check.

Training needs a Kaggle GPU. Each file in `training/` starts with the `pip install` line to
run in a first cell. Restart the kernel, then run the file in a second cell. Setting
`SMOKE_TEST=1` first runs a two-minute check of the environment.

## Repository layout

```
src/data.py            LEDGAR loading, split guards, labels, manifests, prompts, output schema
src/llm.py             Batch API client, usage and cost, spend ledger
src/evaluation.py      metrics, bootstrap, McNemar, routing signals, calibration, cost model
src/service.py         FastAPI app, ONNX encoder, startup check (demo page in src/static/)
training/              Kaggle training scripts for DeBERTa and QLoRA
scripts/               evaluate.py (local, no API) and run_llm_baseline.py (spends money, needs --confirm)
tests/                 pytest suite
configs/               prices, service config, frozen manifests, prompts, router threshold
results/               result summaries and the append-only spend ledger
docs/figures/          report figures
```

## Licence

The code is MIT licensed ([LICENSE](LICENSE)). The model weights on the
[Hugging Face Hub](https://huggingface.co/sidharthjatt/deberta-v3-base-ledgar)
(`model.onnx` sha256 `e70fb095…0200`) are CC-BY-4.0, because they are derived from LEDGAR
(CC-BY-4.0) and `microsoft/deberta-v3-base` (MIT). This is a research project and not
legal advice.
