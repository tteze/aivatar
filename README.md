# aivatar — POC d'avatar IA conversationnel, 100 % open weights auto-hébergés

Un personnage en vidéo, dans le navigateur, avec qui on parle à voix haute. Tout tourne en local sur
un seul GPU NVIDIA (~20 Go de VRAM), sans aucune API externe.

```
Navigateur ── micro (WebSocket) ──► avatar ──► stt  Kyutai STT 1B en/fr   (transcription en continu + détection de fin de phrase)
    ▲                                 │   ──► llm  Mistral Ministral 3 8B   (llama.cpp, réponse en streaming)
    │                                 │   ──► tts  Kyutai TTS 1.6B en/fr    (synthèse en streaming, démarre avant la fin du LLM)
    └── image + audio, 25 i/s ────────┘   └─► MuseTalk 1.5               (lip-sync temps réel sur une vidéo du personnage)
```

| Brique | Modèle (HuggingFace) | Origine | Licence |
|---|---|---|---|
| Speech-to-text | [`kyutai/stt-1b-en_fr`](https://huggingface.co/kyutai/stt-1b-en_fr) | Kyutai (FR) | CC-BY 4.0 |
| LLM | [`mistralai/Ministral-3-8B-Instruct-2512-GGUF`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF) | Mistral AI (FR) | Apache 2.0 |
| Text-to-speech | [`kyutai/tts-1.6b-en_fr`](https://huggingface.co/kyutai/tts-1.6b-en_fr) + [`kyutai/tts-voices`](https://huggingface.co/kyutai/tts-voices) | Kyutai (FR) | CC-BY 4.0 (voix : voir chaque voix) |
| Vidéo / lip-sync | [`TMElyralab/MuseTalk`](https://huggingface.co/TMElyralab/MuseTalk) v1.5 (+ sd-vae-ft-mse, whisper-tiny) | Tencent Music | MIT |

## Lancer sur le PC Windows (GPU NVIDIA)

### Prérequis (une fois)
1. Pilote NVIDIA récent. Vérifier dans PowerShell : `nvidia-smi`.
2. [Docker Desktop](https://www.docker.com/products/docker-desktop/) avec le moteur **WSL 2** (option par défaut).
3. Vérifier que Docker voit le GPU :
   ```powershell
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```
4. Environ 60 Go d'espace disque libre (images Docker + modèles).

### Démarrage
```powershell
git clone git@github.com:tteze/aivatar.git
cd aivatar
copy .env.example .env      # facultatif : voix, vidéo du personnage, LLM...
docker compose up --build
```

Le **premier lancement est long** (30 à 45 min selon la connexion) : compilation de `moshi-server` (Rust/CUDA),
téléchargement d'environ 15 Go de modèles, préparation de l'avatar. Les lancements suivants prennent une à deux minutes :
tout est conservé dans des volumes Docker.

Le service est prêt quand les logs affichent `Avatar prêt` et que `docker compose ps` montre les 4 services `healthy`.

### Utilisation
- Sur le PC lui-même : **http://localhost:8080**
- Depuis une autre machine du réseau : **https://&lt;ip-du-pc&gt;:8443** (certificat auto-signé : accepter l'avertissement ;
  le HTTPS est obligatoire pour que le navigateur autorise le micro). Autoriser le port 8443 dans le pare-feu Windows si besoin.
- Cliquer sur « Démarrer la conversation », autoriser le micro, parler. L'avatar se présente d'abord.
- On peut lui couper la parole (à la voix ou avec le bouton). **Utiliser un casque** si l'avatar s'interrompt tout seul en s'entendant.
- Le champ texte permet d'écrire au lieu de parler.
- Le panneau de droite affiche les latences (fin de parole → début de la réponse).

Navigateur recommandé : Chrome ou Edge.

## Personnaliser

| Quoi | Comment |
|---|---|
| Personnage (vidéo) | Déposer une vidéo de 5 à 30 s dans `assets/` (visage de face, bien éclairé, bouche plutôt fermée, peu de mouvements de tête) puis `AVATAR_VIDEO=mavideo.mp4` dans `.env`. Une image fixe fonctionne aussi. Sans rien, la vidéo d'exemple de MuseTalk est utilisée. Uniquement des personnes ayant donné leur accord, ou des visages générés. |
| Personnalité | Modifier `persona.txt` (prompt système), puis `docker compose restart avatar`. |
| Voix | `TTS_VOICE` dans `.env` (voix FR : `unmute-prod-website/developpeuse-3.wav`, `unmute-prod-website/fabieng-enhanced-v2.wav`). |
| LLM | `LLM_HF_REPO` dans `.env`, au format `repo-gguf:quantization` (ex. `mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M` pour économiser de la VRAM). |

Les autres réglages (température du LLM, taille des lots MuseTalk, qualité JPEG...) sont dans [avatar/config.py](avatar/config.py).

## Développer sans GPU (mode MOCK)

Pour travailler sur l'interface ou l'orchestration sur une machine sans GPU :
```bash
uv venv && uv pip install -r requirements-dev.txt
MOCK=1 .venv/bin/python -m avatar.app      # puis http://localhost:8080
```
`MOCK=1` simule les 4 briques (avatar dessiné, voix bip, réponses fixes ; utiliser la saisie texte).
On peut ne simuler que certaines briques, par ex. `MOCK=lipsync` avec les vrais services STT/TTS/LLM
(`STT_URL`, `TTS_URL`, `LLM_URL`).

## Architecture du code

- [docker-compose.yml](docker-compose.yml) : les 4 services et les volumes de cache.
- [docker/moshi/](docker/moshi/) : image `moshi-server` (Kyutai) et configs STT/TTS, reprises de [kyutai-labs/unmute](https://github.com/kyutai-labs/unmute).
- [avatar/session.py](avatar/session.py) : une conversation. Gère les tours de parole : la fin de phrase est détectée par la prédiction de pause du STT, puis on vide le STT pour récupérer les derniers mots. Gère aussi les interruptions et l'enchaînement LLM → TTS → lip-sync.
- [avatar/av.py](avatar/av.py) : horloge à 25 i/s. Chaque paquet envoyé au navigateur contient une image JPEG et ses 40 ms d'audio, ce qui garantit la synchro labiale par construction.
- [avatar/lipsync/](avatar/lipsync/) : MuseTalk en streaming. La préparation de l'avatar est faite une fois puis mise en cache ; elle utilise `face-alignment` à la place de mmpose/DWPose, ce qui évite mmcv et permet un PyTorch récent compatible RTX 50xx.
- [avatar/stt_client.py](avatar/stt_client.py), [tts_client.py](avatar/tts_client.py), [llm_client.py](avatar/llm_client.py) : clients des 3 services.
- [web/](web/) : interface. Capture micro et lecture audio en AudioWorklet ; chaque image est affichée quand son audio est joué.

## Alternatives envisagées

- **STT Mistral** : [`Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (via vLLM). Il est plus précis mais prend environ 10 Go de VRAM, ce qui dépasse 24 Go avec le reste. Il faudrait réécrire `stt_client.py` pour l'API realtime de vLLM.
- **TTS plus léger** : [`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts), 100M paramètres, tourne sur CPU, FR disponible.
- **LLM plus gros** : Ministral 3 14B ou Mistral Small, si la VRAM le permet (réduire `LLM_CONTEXT`).

## Limites connues du POC

- Un seul utilisateur à la fois : une nouvelle connexion remplace la précédente.
- En cas d'interruption, l'historique conserve toute la réponse générée par le LLM, pas seulement la partie déjà prononcée.
- Le premier démarrage de `moshi-server` compile du Rust/CUDA : si la compilation échoue, voir `docker compose logs stt`.
