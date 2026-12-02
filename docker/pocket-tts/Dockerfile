# Kyutai Pocket TTS (100M paramètres) : synthèse vocale sur CPU, ~200 ms avant le premier son.
# Libère le GPU pour le STT et le LLM (cartes 8 Go).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# PyTorch CPU uniquement (évite plusieurs Go de bibliothèques CUDA inutiles).
RUN pip install "pocket-tts==4.0.1" --extra-index-url https://download.pytorch.org/whl/cpu

EXPOSE 8000
HEALTHCHECK --start-period=10m --interval=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
ENTRYPOINT ["pocket-tts", "serve", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--language", "french"]
