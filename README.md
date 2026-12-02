# aivatar — POC d'avatar IA conversationnel (personnage 3D anime), 100 % open weights

Un personnage 3D de style anime, dans le navigateur, avec qui on parle à voix haute. Les modèles tournent
en local (GPU NVIDIA de **8 Go** suffisant), sans aucune API externe. Pour un essai rapide sans GPU, le LLM peut
être remplacé par une API (Claude, ou toute API compatible OpenAI) : voir « Essai rapide sans GPU ».

[![Démo : Marc, mécanicien virtuel, répond à une question sur des freins qui grincent](docs/demo.jpg)](docs/demo.mp4)

*Démo (14 s, avec le son) : [docs/demo.mp4](docs/demo.mp4). Essai sans GPU : voix Pocket TTS sur CPU, LLM Claude, question tapée au clavier.*

## Comment fonctionne l'avatar (pas de modèle de génération vidéo)

Le personnage n'est **pas une vidéo générée par une IA** : c'est un modèle 3D au format
[VRM](https://vrm.dev/en/) (format ouvert d'avatar, basé sur glTF), affiché dans le navigateur avec three.js et
[three-vrm](https://github.com/pixiv/three-vrm). Aucun GPU serveur n'est donc nécessaire pour l'image, et
l'animation est instantanée.

- **Bouche** : le serveur envoie l'audio avec l'horodatage de chaque mot. Le navigateur convertit le mot en cours
  en formes de bouche françaises (`aa ee ih oh ou`, expressions standard de tout VRM), modulées par le volume du son.
- **Vie** : clignements, respiration, petits mouvements de tête, regard vers la caméra, attitudes « écoute » et « réfléchit » selon l'état
  de la conversation, tout est procédural, dans [web/avatar3d.js](web/avatar3d.js).
- **Changer de personnage** : n'importe quel fichier `.vrm` (VRM 0.x ou 1.0) fonctionne, par exemple un personnage
  créé gratuitement dans [VRoid Studio](https://vroid.com/en/studio) aux couleurs d'une marque. Voir « Personnaliser ».

```
Navigateur ── micro (WebSocket) ──► avatar ──► stt  Kyutai STT 1B en/fr     GPU  transcription en continu + fin de phrase
    ▲                                 │   ──► llm  Mistral Ministral 3 3B     GPU  réponse en streaming (llama.cpp)
    │                                 │   ──► tts  Kyutai Pocket TTS (fr)     CPU  synthèse phrase par phrase
    └── audio + horodatage des mots ──┘
Personnage VRM rendu dans le navigateur (three.js + three-vrm) : bouche synchronisée sur la voix,
clignements, respiration, regard, attitudes « écoute » / « réfléchit ».
```

| Brique | Modèle (HuggingFace) | Où | Licence |
|---|---|---|---|
| Speech-to-text | [`kyutai/stt-1b-en_fr`](https://huggingface.co/kyutai/stt-1b-en_fr) | GPU ~3 Go | CC-BY 4.0 |
| LLM | [`mistralai/Ministral-3-3B-Instruct-2512-GGUF`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) (Q5_K_M) | GPU ~3 Go | Apache 2.0 |
| Text-to-speech | [`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts), voix FR « charles » | CPU (2 cœurs) | CC-BY 4.0 |
| Personnage | « Marc » = `Base_Male` (VRoid, pixiv), voir [web/models/](web/models/README.md) | navigateur | CC0 |

Avec une carte plus grosse, on peut monter en gamme sans changer de code : Ministral 8B/14B, et Kyutai TTS 1.6B
sur GPU (streaming mot à mot, meilleure voix). Voir « Personnaliser ».

## Lancer sur le PC Windows (GPU NVIDIA)

### Prérequis (une fois)
1. Pilote NVIDIA récent. Vérifier dans PowerShell : `nvidia-smi`.
2. [Docker Desktop](https://www.docker.com/products/docker-desktop/) avec le moteur **WSL 2** (option par défaut).
3. Vérifier que Docker voit le GPU :
   ```powershell
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```
4. Environ 30 Go d'espace disque libre.

### Démarrage
```powershell
git clone git@github.com:tteze/aivatar.git
cd aivatar
copy .env.example .env      # facultatif
docker compose up --build
```

Le **premier lancement est long** (20 à 40 min) : compilation de `moshi-server` (Rust/CUDA, pour le STT) et
téléchargement d'environ 5 Go de modèles. Les lancements suivants prennent une à deux minutes : tout est conservé
dans des volumes Docker. C'est prêt quand `docker compose ps` montre les services `healthy`.

### Utilisation
- Sur le PC lui-même : **http://localhost:8080**
- Depuis une autre machine du réseau : **https://&lt;ip-du-pc&gt;:8443** (certificat auto-signé : accepter l'avertissement ;
  le HTTPS est obligatoire pour que le navigateur autorise le micro). Autoriser le port 8443 dans le pare-feu Windows si besoin.
- Cliquer sur « Démarrer la conversation », autoriser le micro, parler. L'avatar se présente d'abord.
- On peut lui couper la parole (à la voix ou avec le bouton). **Utiliser un casque** si l'avatar s'interrompt tout seul en s'entendant.
- Le champ texte permet d'écrire au lieu de parler. Le panneau de droite affiche les latences.

Navigateur recommandé : Chrome ou Edge (WebGL requis).

## Personnaliser

| Quoi | Comment |
|---|---|
| Personnage | Créer un personnage original dans [VRoid Studio](https://vroid.com/en/studio) (gratuit) et l'exporter en `.vrm`, ou en télécharger un sur [VRoid Hub](https://hub.vroid.com) dont la licence autorise l'usage comme avatar. Le déposer dans `assets/`, puis `AVATAR_MODEL=monperso.vrm` dans `.env`. Les VRM 0.x et 1.0 sont acceptés. |
| Personnalité | Modifier `persona.txt` (prompt système), puis `docker compose restart avatar`. |
| Voix | `POCKET_TTS_VOICE` dans `.env` : vide = « charles » (autres voix FR : jean, paul, michael, estelle...) ; ou un fichier audio de quelques secondes (`hf://...` ou URL) pour cloner une voix (avec l'accord de la personne). |
| LLM | `LLM_HF_REPO` dans `.env` (voir les tailles conseillées par quantité de VRAM dans `.env.example`). |
| TTS sur GPU (≥ 16 Go) | `TTS_BACKEND=kyutai` dans `.env`, puis `docker compose --profile kyutai-tts up --build`. |

Animations et cadrage : [web/avatar3d.js](web/avatar3d.js). Dans la console du navigateur, l'objet `avatar` permet
d'inspecter l'état (ex. `avatar.mouth`).

## Essai rapide sans GPU (LLM en API : Claude, Grok...)

Sur n'importe quelle machine (Linux/macOS, sans GPU) : voix réelle Pocket TTS sur le CPU, réponses d'un LLM
distant (Claude, ou toute API compatible OpenAI), personnage 3D réel. Pas de micro (le STT Kyutai a besoin du GPU) : on écrit au clavier.
Prérequis : [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python est installé automatiquement) et une clé d'API.

```bash
git clone https://github.com/tteze/aivatar.git && cd aivatar
cp .env.example .env        # puis renseigner LLM_API_KEY
./scripts/dev-local.sh      # premier lancement : ~300 Mo de modèle TTS téléchargés
```

1. Dans `.env` (copier `.env.example`), pour **Claude** : `LLM_API_KEY=sk-ant-...` suffit (fournisseur détecté
   d'après la clé ; `LLM_MODEL` vide = `claude-opus-5-5`, ou `claude-haiku-5-5` pour répondre plus vite ;
   `LLM_EFFORT=low` par défaut). Le texte des conversations est alors envoyé à Anthropic.
   Pour une API compatible OpenAI, ex. **Grok** :
   ```
   LLM_URL=https://api.x.ai
   LLM_API_KEY=xai-...
   ```
   `LLM_MODEL` vide = choix automatique d'un modèle rapide parmi ceux de la clé (liste affichée au démarrage
   de la première conversation) ; ou le forcer, ex. `LLM_MODEL=grok-...`.
   Le texte des conversations est alors envoyé à xAI.
2. `./scripts/dev-local.sh` puis ouvrir http://localhost:8080.

Les mêmes variables fonctionnent dans `.env` sur le PC Windows avec `docker compose` (le LLM local démarre quand même
mais n'est pas utilisé).

## Développer sans GPU (mode MOCK)

```bash
uv venv && uv pip install -r requirements-dev.txt
MOCK=1 .venv/bin/python -m avatar.app      # puis http://localhost:8080
```
`MOCK=1` simule STT, LLM et TTS (voix « bip », réponses fixes ; utiliser la saisie texte). Le personnage 3D est le vrai.
On peut ne simuler que certaines briques, par ex. `MOCK=llm`, avec les URL des vrais services (`STT_URL`, `LLM_URL`, `POCKET_TTS_URL`).

## Architecture du code

- [docker-compose.yml](docker-compose.yml) : services et volumes de cache.
- [docker/moshi/](docker/moshi/) : image `moshi-server` (Kyutai) et configs STT/TTS, reprises de [kyutai-labs/unmute](https://github.com/kyutai-labs/unmute).
- [docker/pocket-tts/](docker/pocket-tts/) : serveur Pocket TTS (CPU).
- [avatar/session.py](avatar/session.py) : une conversation — tours de parole (fin de phrase détectée par la prédiction
  de pause du STT, puis « vidage » du STT pour récupérer les derniers mots), interruptions, enchaînement LLM → TTS.
- [avatar/av.py](avatar/av.py) : flux audio cadencé en temps réel (paquets de 40 ms, tour + position) ; le navigateur
  sait ainsi quand chaque mot est prononcé.
- [avatar/tts_client.py](avatar/tts_client.py) : Pocket TTS (phrase par phrase, horodatage des mots estimé) et Kyutai TTS (mot à mot, horodatage exact).
- [web/avatar3d.js](web/avatar3d.js) : rendu VRM, animations, conversion mots français → formes de bouche (`aa ee ih oh ou`).
- [web/app.js](web/app.js), [web/worklets.js](web/worklets.js) : micro, lecture audio, bouche = forme du mot en cours × volume du son.

Version précédente avec avatar vidéo réaliste (lip-sync MuseTalk, GPU 24 Go) : tag git `musetalk`.

## Limites connues du POC

- Un seul utilisateur à la fois (une nouvelle connexion remplace la précédente).
- Avec Pocket TTS, la synthèse se fait phrase par phrase : légère reprise de souffle entre les phrases, et horodatage
  des mots approximatif (les premiers mots d'une phrase sont animés au volume seul).
- En cas d'interruption, l'historique conserve toute la réponse générée par le LLM, pas seulement la partie prononcée.
- Le premier démarrage de `moshi-server` compile du Rust/CUDA : en cas d'échec, voir `docker compose logs stt`.
