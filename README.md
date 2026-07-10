# Production-Ready LLM API

A simple FastAPI service that exposes a text-generation endpoint powered by a TinyLlama model.

## Features
- FastAPI endpoint for text generation
- Model loaded once during app startup
- Pydantic request/response schemas

## Requirements
- Python 3.10+
- pip

## Install
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
fastapi dev main.py
```

## Example request
```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Write a short poem about the sea","max_tokens":80}'
```
