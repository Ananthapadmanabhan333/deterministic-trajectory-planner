FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY planner/ planner/
COPY benchmarks/ benchmarks/
COPY tests/ tests/

RUN pip install --no-cache-dir .[dev]

CMD ["python", "benchmarks/run_benchmark.py"]
