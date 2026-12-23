# syntax=docker/dockerfile:1
# Both bases use Debian Bookworm. Digests pin the upstream multi-platform indices.
FROM node:24.24.0-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS node
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
LABEL org.opencontainers.image.title="Goat vocalization audit" \
      org.opencontainers.image.source="https://github.com/SLRICHRIS/goat-vocalization-audit"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 LANG=C.UTF-8
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 reviewer \
    && node --version && python --version
WORKDIR /study
COPY environment/verify.lock environment/verify.lock
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps -r environment/verify.lock \
    && python -m pip check
COPY . .
USER reviewer
RUN python scripts/check_repository.py && python tests/check_release.py
ENTRYPOINT ["python", "scripts/study.py", "--installed"]
CMD ["--jobs", "2"]
