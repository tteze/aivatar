"""Configuration via variables d'environnement."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Lit ROOT/.env (hors Docker) sans écraser les variables déjà définies."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


# MOCK=1 : STT/LLM/TTS factices, pour tester l'interface et l'orchestration sans GPU.
# On peut aussi ne simuler que certaines briques : MOCK=llm ou MOCK=llm,tts
_mock = _env("MOCK", "0").lower()
_MOCK_ALL = _mock in ("1", "true", "yes", "on", "all")
_MOCK_SET = set() if _MOCK_ALL or _mock in ("0", "false", "no", "off") else {m.strip() for m in _mock.split(",")}
MOCK_STT = _MOCK_ALL or "stt" in _MOCK_SET
MOCK_LLM = _MOCK_ALL or "llm" in _MOCK_SET
MOCK_TTS = _MOCK_ALL or "tts" in _MOCK_SET
MOCK = MOCK_STT or MOCK_LLM or MOCK_TTS

STT_URL = _env("STT_URL", "ws://localhost:8090")
TTS_URL = _env("TTS_URL", "ws://localhost:8089")
# LLM : llama.cpp local par défaut ; ou toute API compatible OpenAI, ex. xAI Grok :
#   LLM_URL=https://api.x.ai  LLM_API_KEY=xai-...  (LLM_MODEL vide = choix automatique d'un modèle rapide)
LLM_URL = _env("LLM_URL", "http://localhost:8091")
LLM_API_KEY = _env("LLM_API_KEY", "")
LLM_MODEL = _env("LLM_MODEL", "")  # ignoré par llama.cpp (un seul modèle servi)
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "300"))
# Fournisseur : "openai" (llama.cpp local ou API compatible) ou "anthropic" (Claude).
# Vide = automatique : "anthropic" si la clé est une clé Anthropic (sk-ant-...).
LLM_PROVIDER = (_env("LLM_PROVIDER", "") or ("anthropic" if LLM_API_KEY.startswith("sk-ant-") else "openai")).lower()
# Claude : niveau de réflexion (low = réponse plus rapide, adapté à l'oral)
LLM_EFFORT = _env("LLM_EFFORT", "low")
KYUTAI_API_KEY = _env("KYUTAI_API_KEY", "public_token")
# TTS : "pocket" (Kyutai Pocket TTS sur CPU, défaut, adapté aux GPU 8 Go)
#    ou "kyutai" (Kyutai TTS 1.6B sur GPU, streaming mot à mot, GPU >= 16 Go)
TTS_BACKEND = _env("TTS_BACKEND", "pocket").lower()
POCKET_TTS_URL = _env("POCKET_TTS_URL", "http://localhost:8000")
POCKET_TTS_VOICE = _env("POCKET_TTS_VOICE", "charles")  # voix masculine FR ; ex. estelle (féminine), jean, paul
TTS_VOICE = _env("TTS_VOICE", "unmute-prod-website/developpeuse-3.wav")  # backend kyutai

PERSONA_FILE = Path(_env("PERSONA_FILE", str(ROOT / "persona.txt")))
GREETING = _bool("GREETING", True)
BARGE_IN = _bool("BARGE_IN", True)

CACHE_DIR = Path(_env("CACHE_DIR", str(ROOT / "cache")))
ASSETS_DIR = ROOT / "assets"
# Personnage 3D (fichier .vrm déposé dans assets/). Vide = web/models/marc.vrm (Marc, CC0).
_model = _env("AVATAR_MODEL", "")
if _model:
    AVATAR_MODEL = Path(_model) if os.path.isabs(_model) else ASSETS_DIR / _model
else:
    AVATAR_MODEL = ROOT / "web" / "models" / "marc.vrm"

HTTP_PORT = int(_env("HTTP_PORT", "8080"))
HTTPS_PORT = int(_env("HTTPS_PORT", "8443"))  # 0 pour désactiver
# Nombre de paquets de 40 ms mis en tampon avant de démarrer la lecture d'une réponse.
PREBUFFER_PACKETS = int(_env("PREBUFFER_PACKETS", "4"))

# Constantes audio/vidéo
SAMPLE_RATE = 24000  # Kyutai STT/TTS travaillent en 24 kHz
STT_FRAME = 1920  # 80 ms
SAMPLES_PER_PACKET = 960  # 40 ms
