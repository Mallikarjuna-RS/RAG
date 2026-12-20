# Lesson 9: package the RAG API into one image that runs anywhere.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# 1. libraries first (this layer is cached, so rebuilding after a code change is fast)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. only the code the API needs
COPY api.py answer.py indexing.py fake_embed.py ./

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
