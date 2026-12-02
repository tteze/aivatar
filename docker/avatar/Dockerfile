# Service avatar : orchestrateur (aiohttp) + interface web.
# Le personnage 3D est rendu dans le navigateur : ce conteneur n'a pas besoin de GPU.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY docker/avatar/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

WORKDIR /app
COPY avatar ./avatar
COPY web ./web
COPY persona.txt ./persona.txt

ENV CACHE_DIR=/cache
EXPOSE 8080 8443
HEALTHCHECK --interval=30s CMD curl -fs http://localhost:8080/health || exit 1
CMD ["python", "-m", "avatar.app"]
