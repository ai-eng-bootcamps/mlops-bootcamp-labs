# Dockerfile — containerize the capstone serving API (src/serve.py)
#
# This is the "containerize the serving layer" upgrade from whats-next.md
# section 4. The image holds the CODE only — no model. The MLflow store
# (mlruns.db + mlruns/) is mounted at runtime, because the capstone's
# file-based registry records absolute file:// artifact URIs at training
# time, so the store must appear inside the container at the same absolute
# path where training created it. That constraint is itself the lesson:
# a file-based registry couples artifacts to a filesystem layout, which is
# exactly why production registries use location-independent URIs (s3://,
# gs://) — Module 4's artifact-loading tradeoff made concrete.
#
# Build (from the directory that holds this Dockerfile: module-9/ in your labs clone, or your repo root after the portfolio copy):
#   docker build -t wine-classifier .
# The labs repository has no .dockerignore: first create it next to this file
# (lab Phase 7.3 lists its contents); without it, .venv/ and mlruns/ are sent
# into the build context.
#
# Run (after src/train.py has populated mlruns.db + mlruns/ on the host):
#   docker run --rm -p 8080:8080 \
#     -v "$PWD/mlruns.db:$PWD/mlruns.db" \
#     -v "$PWD/mlruns:$PWD/mlruns" \
#     -e MLFLOW_TRACKING_URI="sqlite:///$PWD/mlruns.db" \
#     wine-classifier
#
#   curl -s http://localhost:8080/health

# slim base: full python:3.14 is ~1GB of build toolchains and docs the
# server never uses; slim is under 200MB, and every capstone dependency
# ships manylinux wheels, so nothing needs compiling at install time.
FROM python:3.14.5-slim

# uv as two static binaries from its official image, pinned to an exact
# version so a rebuild cannot pick up a different installer.
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

WORKDIR /app

# Layer ordering for cache: pyproject.toml changes rarely, src/ changes
# often. Copying it and installing the dependencies FIRST means Docker reuses
# the (slow, ~200MB) install layer on every code-only rebuild and only re-runs
# the (fast) src/ copy below.
COPY pyproject.toml .

# No venv inside the container — the container IS the isolation boundary;
# its system site-packages belong to this image alone, so uv installs the
# pyproject.toml dependencies into the system Python. --no-cache skips uv's
# download cache, which would only bloat the image layer.
RUN uv pip install --system --no-cache -r pyproject.toml

COPY src/ ./src/

EXPOSE 8080

# serve.py binds 0.0.0.0:8080 and reads MLFLOW_TRACKING_URI from the
# environment, so the runtime store location is injected at `docker run`
# time — the image stays model-agnostic.
CMD ["python", "src/serve.py"]
