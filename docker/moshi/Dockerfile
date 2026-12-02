# moshi-server (Kyutai) pour STT et TTS. Adapté de kyutai-labs/unmute (services/moshi-server/public.Dockerfile).
# Le binaire est compilé au premier démarrage (il faut le GPU pour détecter la compute capability),
# puis mis en cache dans le volume /app/target.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl build-essential ca-certificates libssl-dev git pkg-config cmake wget dos2unix \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://sh.rustup.rs -sSf | sh -s -- -y
ENV PATH="/root/.cargo/bin:$PATH"
COPY --from=ghcr.io/astral-sh/uv:0.7.2 /uv /uvx /bin/

WORKDIR /app

# Environnement Python du module TTS (version figée identique à unmute).
ARG MOSHI_REV=4fae088e130f6b44d489aefc0ef1836745e921de
RUN mkdir -p moshi-server \
    && wget -q -O moshi-server/pyproject.toml https://raw.githubusercontent.com/kyutai-labs/moshi/${MOSHI_REV}/rust/moshi-server/pyproject.toml \
    && wget -q -O moshi-server/uv.lock https://raw.githubusercontent.com/kyutai-labs/moshi/${MOSHI_REV}/rust/moshi-server/uv.lock

COPY configs ./configs
COPY start.sh ./start.sh
RUN dos2unix ./start.sh && chmod +x ./start.sh

ENV RUST_BACKTRACE=1
EXPOSE 8080
HEALTHCHECK --start-period=30m --interval=30s \
    CMD curl --fail http://localhost:8080/api/build_info || exit 1

ENTRYPOINT ["uv", "run", "--locked", "--project", "./moshi-server", "./start.sh"]
