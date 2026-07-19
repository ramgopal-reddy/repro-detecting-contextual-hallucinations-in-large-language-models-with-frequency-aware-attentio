FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONPATH=/app/transformers-4.32.0/src

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv \
    git wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --break-system-packages -r requirements.txt

COPY . .

RUN chmod +x run_pipeline.py

ENTRYPOINT ["python3", "run_pipeline.py"]
