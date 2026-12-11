FROM python:3.11-slim

WORKDIR /srv/slipcast
ENV PYTHONPATH=/srv/slipcast/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "slipcast_sync.cli"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
