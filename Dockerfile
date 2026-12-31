# API et interface de démonstration, sans PyTorch : le modèle est servi à part par vLLM
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /bin/

WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Dépendances du groupe « api » seulement, aux versions de uv.lock
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group api --no-cache

COPY mlops/ mlops/

# Le serveur ne tourne pas en root
RUN useradd --create-home app
USER app

# Cloud Run impose le port par la variable PORT
CMD ["sh", "-c", "exec uvicorn mlops.interface:app --host 0.0.0.0 --port ${PORT:-8080}"]
