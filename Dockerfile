# The trained model is mounted at run time, never baked in: it is derived from NDA data.
#   docker build -t ltot .
#   docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" ltot
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra serve && useradd --create-home app
USER app
EXPOSE 8000
CMD [".venv/bin/uvicorn", "ltot.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
