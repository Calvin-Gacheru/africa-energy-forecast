FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md Makefile ./
COPY src ./src
RUN pip install --no-cache-dir .
# Runs the whole pipeline; mount ./reports to keep the dashboard.
CMD ["make", "all"]
