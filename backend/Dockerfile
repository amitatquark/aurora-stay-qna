
FROM python:3.13-slim

WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/huggingface

# CPU-only torch first, so sentence-transformers doesn't pull the CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2', \
model_kwargs={'device':'cpu'}, encode_kwargs={'normalize_embeddings': True})"

COPY . .

ENV TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

CMD ["gunicorn", "-w", "1", "--timeout", "240", "-b", "0.0.0.0:7860", "app:rag_api"]
