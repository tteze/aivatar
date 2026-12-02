"""Serveur web : interface (web/), WebSocket /ws, santé /health. HTTP :8080 et HTTPS :8443."""

from __future__ import annotations

import asyncio
import datetime
import logging
import ssl
from pathlib import Path

from aiohttp import web

from . import config
from .lipsync import LipSyncEngine, load_engine
from .session import Session

log = logging.getLogger("avatar")
WEB_DIR = config.ROOT / "web"


class State:
    engine: LipSyncEngine | None = None
    error: str | None = None
    session: Session | None = None


async def _load_engine(app: web.Application) -> None:
    try:
        State.engine = await asyncio.to_thread(load_engine, config.MOCK_LIPSYNC)
        log.info("Avatar prêt — ouvrir http://localhost:%d ou https://<ip>:%d", config.HTTP_PORT, config.HTTPS_PORT)
    except Exception as e:  # noqa: BLE001
        log.exception("Échec du chargement du lip-sync")
        State.error = f"{type(e).__name__}: {e}"


async def on_startup(app: web.Application) -> None:
    app["loader"] = asyncio.create_task(_load_engine(app))


async def _no_cache(request: web.Request, response: web.StreamResponse) -> None:
    # POC : toujours servir la dernière version de l'interface.
    if not request.path.startswith("/ws"):
        response.headers["Cache-Control"] = "no-cache"


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(WEB_DIR / "index.html")


async def health(request: web.Request) -> web.Response:
    if State.error:
        return web.json_response({"status": "error", "error": State.error}, status=500)
    if State.engine is None:
        return web.json_response({"status": "loading"}, status=503)
    return web.json_response({"status": "ok", "mock": config.MOCK})


async def websocket(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=0, heartbeat=20)
    await ws.prepare(request)
    if State.engine is None:
        await ws.send_json({"type": "error", "message": State.error or "Avatar en cours de chargement, réessayez dans un instant."})
        await ws.close()
        return ws
    # POC mono-utilisateur : une nouvelle connexion remplace la précédente (GPU partagé).
    if State.session is not None and not State.session.ws.closed:
        log.info("Nouvelle connexion : fermeture de la session précédente")
        await State.session.ws.close()
    session = Session(ws, State.engine)
    State.session = session
    log.info("Session ouverte (%s)", request.remote)
    try:
        await session.run()
    except Exception as e:  # noqa: BLE001
        log.exception("Erreur de session")
        if not ws.closed:
            await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
    finally:
        if not ws.closed:
            await ws.close()
        log.info("Session fermée")
    return ws


def _ssl_context() -> ssl.SSLContext:
    """Certificat auto-signé (généré une fois) : le micro exige HTTPS hors de localhost."""
    cert_dir = config.CACHE_DIR / "certs"
    cert, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    if not cert.exists():
        _make_self_signed(cert, key)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    return ctx


def _make_self_signed(cert: Path, key: Path) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    cert.parent.mkdir(parents=True, exist_ok=True)
    pkey = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "aivatar-poc")])
    now = datetime.datetime.now(datetime.timezone.utc)
    crt = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(pkey.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .sign(pkey, hashes.SHA256())
    )
    key.write_bytes(
        pkey.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    cert.write_bytes(crt.public_bytes(serialization.Encoding.PEM))


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_response_prepare.append(_no_cache)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/ws", websocket)
    app.router.add_static("/static", WEB_DIR)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", config.HTTP_PORT).start()
    log.info("HTTP sur :%d", config.HTTP_PORT)
    if config.HTTPS_PORT:
        await web.TCPSite(runner, "0.0.0.0", config.HTTPS_PORT, ssl_context=_ssl_context()).start()
        log.info("HTTPS sur :%d", config.HTTPS_PORT)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
