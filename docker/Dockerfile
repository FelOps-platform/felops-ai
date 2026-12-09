FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir .
COPY config ./config
COPY prompts ./prompts
COPY fixtures/catalog ./fixtures/catalog
RUN mkdir -p /data/ingested_images && chmod 755 /data/ingested_images
CMD ["uvicorn", "felops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
