# DocFlow API. OCR runs on CPU (ONNX); the LLM is reached over HTTP (Ollama), so the image stays small.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV (pulled in by RapidOCR) needs these shared libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 docflow

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY docflow/ docflow/
RUN chown -R docflow /app
USER docflow

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "docflow.api:app", "--host", "0.0.0.0", "--port", "8000"]
