# The classification service: ONNX FP32 encoder behind FastAPI, CPU only.
#
# The model is not in the image. Mount it and point TIER0_MODEL_DIR at it:
#   docker build -t cost-aware-contract-intelligence:local .
#   docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" \
#     -e TIER0_MODEL_DIR=/models/onnx_ce10ep_1_fp32 cost-aware-contract-intelligence:local
#
# The port opens at once; /classify returns 503 until the 200-row startup canary passes.
# The canary loads LEDGAR from the Hugging Face Hub, so the container needs network.

FROM python:3.11-slim

LABEL org.opencontainers.image.title="Cost-Aware Contract Intelligence" \
      org.opencontainers.image.description="LEDGAR clause classifier: fine-tuned DeBERTa-v3-base, ONNX FP32, FastAPI" \
      org.opencontainers.image.source="https://github.com/sidharthjatt/cost-aware-contract-intelligence"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TIER0_MODEL_DIR=/models/onnx_ce10ep_1_fp32 \
    TIER0_PRECISION=fp32 \
    HF_HOME=/tmp/hf

WORKDIR /app

RUN pip install --no-cache-dir \
      "onnxruntime==1.29.0" \
      "transformers==4.57.6" \
      "sentencepiece>=0.2" \
      "protobuf>=4.25" \
      "numpy>=1.26" \
      "pyyaml>=6.0" \
      "pydantic>=2.7" \
      "fastapi>=0.111" \
      "uvicorn>=0.30" \
      "datasets>=2.19"

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY docs/figures/ /app/docs/figures/

RUN useradd --create-home --uid 10001 serve \
 && mkdir -p /tmp/hf \
 && chown -R serve:serve /app /tmp/hf
USER serve

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn src.service:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
