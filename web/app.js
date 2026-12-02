// Client : micro -> serveur (int16 24 kHz) ; audio de l'avatar -> lecture + animation du personnage 3D.
import { Avatar3D, wordVisemes } from "./avatar3d.js";

const $ = (id) => document.getElementById(id);
const SR = 24000;
const STATE_LABELS = {
  waiting: "à l'écoute",
  user_speaking: "vous parlez",
  thinking: "réfléchit…",
  bot_speaking: "parle",
};

let ws = null;
let playCtx = null;
let micCtx = null;
let player = null;
let micOn = false;
let written = 0; // échantillons envoyés au lecteur (index absolu)
let played = 0; // échantillons joués (rapporté par le lecteur)
let level = 0; // volume du son en cours de lecture
const turnStart = new Map(); // tour -> index absolu de son 1er échantillon
let words = []; // { turn, start, stop, visemes } (secondes dans l'audio du tour)
let botMsg = null;
let userMsg = null;

const avatar = new Avatar3D($("view"));
window.avatar = avatar; // pratique pour déboguer depuis la console

function addMsg(cls, text) {
  const el = document.createElement("div");
  el.className = "msg " + cls;
  el.textContent = text;
  $("log").appendChild(el);
  $("log").scrollTop = $("log").scrollHeight;
  return el;
}

function setState(state) {
  const badge = $("state");
  badge.className = "badge " + state;
  badge.textContent = STATE_LABELS[state] || state;
  $("stop").disabled = !(state === "thinking" || state === "bot_speaking");
  avatar.setState(state);
}

// ---------- chargement du personnage ----------

async function loadModel() {
  try {
    await avatar.load("/model.vrm", (p) => ($("loading").textContent = `Chargement du personnage… ${Math.round(p * 100)} %`));
    $("loading").remove();
    $("start").disabled = false;
  } catch (err) {
    $("loading").textContent = "Impossible de charger le personnage : " + err.message;
  }
}

function render() {
  updateMouth();
  avatar.update();
  requestAnimationFrame(render);
}

// ---------- bouche : mot en cours (texte du TTS) x volume du son ----------

function updateMouth() {
  const open = Math.min(0.8, Math.max(0, (level - 0.01) * 6));
  let viseme = "aa";
  for (const w of words) {
    const t0 = turnStart.get(w.turn);
    if (t0 === undefined) continue;
    const a = t0 + w.start * SR;
    const b = t0 + Math.max(w.stop, w.start + 0.08) * SR;
    if (played >= a && played < b) {
      const i = Math.min(w.visemes.length - 1, Math.floor(((played - a) / (b - a)) * w.visemes.length));
      viseme = w.visemes[i];
      break;
    }
  }
  // Oublier les mots déjà prononcés
  words = words.filter((w) => {
    const t0 = turnStart.get(w.turn);
    return t0 === undefined || t0 + w.stop * SR > played - SR;
  });
  avatar.setMouth({ [viseme]: open });
}

// ---------- audio ----------

async function start() {
  $("start").disabled = true;
  playCtx = new AudioContext({ sampleRate: SR });
  await playCtx.audioWorklet.addModule("/static/worklets.js");
  player = new AudioWorkletNode(playCtx, "avatar-player", { outputChannelCount: [1] });
  player.connect(playCtx.destination);
  player.port.onmessage = (e) => {
    played = e.data.played;
    level = e.data.level;
    $("m-buf").textContent = Math.round((e.data.buffered / SR) * 1000) + " ms";
  };
  connect();
  $("overlay").classList.add("hidden");
  try {
    await startMic();
  } catch (err) {
    addMsg("sys", "Micro indisponible (" + err.name + ") : utilisez la saisie texte.");
  }
}

async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  micCtx = new AudioContext();
  await micCtx.audioWorklet.addModule("/static/worklets.js");
  const cap = new AudioWorkletNode(micCtx, "mic-capture");
  cap.port.onmessage = (e) => {
    if (micOn && ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  micCtx.createMediaStreamSource(stream).connect(cap);
  setMic(true);
  $("mic").disabled = false;
}

function setMic(on) {
  micOn = on;
  $("mic").textContent = on ? "Micro actif" : "Micro coupé";
  $("mic").classList.toggle("on", on);
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => addMsg("sys", "Connecté");
  ws.onclose = () => {
    setState("waiting");
    $("state").textContent = "hors ligne";
    addMsg("sys", "Déconnecté — rechargez la page pour recommencer.");
    $("text").disabled = true;
    document.querySelector("#textform button").disabled = true;
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : onPacket(e.data));
}

function onPacket(buf) {
  // u8 type=2 | u8 flags | u16 | u32 tour | u32 position | audio int16
  const view = new DataView(buf);
  if (view.getUint8(0) !== 2) return;
  const turn = view.getUint32(4, true);
  const offset = view.getUint32(8, true);
  if (turn > 0) turnStart.set(turn, written - offset);
  const pcm = buf.slice(12);
  written += pcm.byteLength / 2;
  player.port.postMessage({ type: "pcm", data: pcm }, [pcm]);
}

function onEvent(msg) {
  switch (msg.type) {
    case "ready":
      setState("waiting");
      $("bargein").checked = msg.barge_in;
      $("text").disabled = false;
      document.querySelector("#textform button").disabled = false;
      if (msg.mock) addMsg("sys", "Mode MOCK : certaines briques sont simulées" + (msg.mock_stt ? " (STT simulé : utilisez la saisie texte)." : "."));
      break;
    case "state":
      setState(msg.state);
      if (msg.state === "thinking") botMsg = null;
      break;
    case "user_text":
      if (msg.text) {
        if (!userMsg) userMsg = addMsg("user partial", msg.text);
        userMsg.textContent = msg.text;
      }
      if (msg.final && userMsg) {
        userMsg.classList.remove("partial");
        userMsg = null;
      }
      break;
    case "bot_text":
      if (!botMsg) botMsg = addMsg("bot", "");
      botMsg.textContent = msg.text;
      $("log").scrollTop = $("log").scrollHeight;
      break;
    case "word":
      words.push({ turn: msg.turn, start: msg.start, stop: msg.stop, visemes: wordVisemes(msg.text) });
      break;
    case "interrupted":
      player.port.postMessage({ type: "flush" });
      played = written;
      words = [];
      if (botMsg) botMsg.textContent += " —";
      botMsg = null;
      break;
    case "latency": {
      const v = msg.values;
      if (v.speech_start !== undefined) $("m-start").textContent = v.speech_start + " ms";
      if (v.llm_first_word !== undefined) $("m-llm").textContent = v.llm_first_word + " ms";
      if (v.tts_first_audio !== undefined) $("m-tts").textContent = v.tts_first_audio + " ms";
      break;
    }
    case "error":
      addMsg("sys", "Erreur : " + msg.message);
      break;
  }
}

$("start").onclick = start;
$("mic").onclick = () => setMic(!micOn);
$("stop").onclick = () => ws && ws.send(JSON.stringify({ type: "interrupt" }));
$("bargein").onchange = (e) => ws && ws.send(JSON.stringify({ type: "config", barge_in: e.target.checked }));
$("textform").onsubmit = (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text || !ws) return;
  ws.send(JSON.stringify({ type: "text", text }));
  $("text").value = "";
};

requestAnimationFrame(render);
loadModel();
