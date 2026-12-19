FROM python:3.12-slim-bookworm
ENV MUJOCO_GL=osmesa MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN --mount=type=secret,id=ca_bundle,mode=0444,target=/etc/ssl/certs/ca-certificates.crt sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends git libosmesa6 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 trainer
RUN --mount=type=secret,id=ca_bundle,mode=0444,target=/etc/ssl/certs/ca-certificates.crt --mount=type=cache,target=/root/.cache/pip python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0

# build.sh supplies a clean, single-commit repository for the existing provenance checks.
WORKDIR /app
COPY --chown=trainer:trainer checkout/ ./
RUN --mount=type=secret,id=ca_bundle,mode=0444,target=/etc/ssl/certs/ca-certificates.crt --mount=type=cache,target=/root/.cache/pip python -m pip install -c constraints.txt -r deploy/batch/requirements.txt -e '.[train,viz]' \
    && python -m pip check \
    && install -d -o trainer -g trainer /app/logs \
    && chown trainer:trainer /app
USER trainer
ARG REVISION
LABEL org.opencontainers.image.revision=$REVISION
RUN test "$(git rev-parse HEAD)" = "$REVISION" && status=$(git status --porcelain) && test -z "$status"
ENTRYPOINT ["python", "-m", "environments.shared.train"]
