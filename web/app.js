// Client : micro -> serveur (int16 24 kHz), paquets image+audio du serveur -> lecture synchronisée.
"use strict";

const $ = (id) => document.getElementById(id);
const SPF = 960; // échantillons audio par image (40 ms à 24 kHz)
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
let micStream = null;
let micOn = false;
let written = 0; // échantillons envoyés au lecteur
let played = 0; // échantillons joués (rapporté par le lecteur)
let frames = []; // { start, bitmap|null, pending: Promise }
let current = null;
let botMsg = null;
let userMsg = null;

const canvas = $("video");
const ctx2d = canvas.getContext("2d");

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
}

async function start() {
  $("start").disabled = true;
  playCtx = new AudioContext({ sampleRate: 24000 });
  await playCtx.audioWorklet.addModule("/static/worklets.js");
  player = new AudioWorkletNode(playCtx, "avatar-player", { outputChannelCount: [1] });
  player.connect(playCtx.destination);
  player.port.onmessage = (e) => {
    played = e.data.played;
    $("m-buf").textContent = Math.round((e.data.buffered / 24000) * 1000) + " ms";
  };

  connect();
  $("overlay").classList.add("hidden");
  requestAnimationFrame(draw);
  try {
    await startMic();
  } catch (err) {
    addMsg("sys", "Micro indisponible (" + err.name + ") : utilisez la saisie texte.");
  }
}

async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  micCtx = new AudioContext();
  await micCtx.audioWorklet.addModule("/static/worklets.js");
  const src = micCtx.createMediaStreamSource(micStream);
  const cap = new AudioWorkletNode(micCtx, "mic-capture");
  cap.port.onmessage = (e) => {
    if (micOn && ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  src.connect(cap);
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
    setState("hors ligne");
    addMsg("sys", "Déconnecté — rechargez la page pour recommencer.");
    $("text").disabled = true;
    document.querySelector("#textform button").disabled = true;
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : onPacket(e.data));
}

function onPacket(buf) {
  const view = new DataView(buf);
  if (view.getUint8(0) !== 1) return;
  const audioLen = view.getUint32(8, true);
  const pcm = buf.slice(12, 12 + audioLen);
  const jpeg = new Blob([new Uint8Array(buf, 12 + audioLen)], { type: "image/jpeg" });
  const frame = { start: written, bitmap: null, dropped: false };
  createImageBitmap(jpeg).then((bmp) => {
    if (frame.dropped) bmp.close();
    else frame.bitmap = bmp;
  });
  frames.push(frame);
  written += audioLen / 2;
  player.port.postMessage({ type: "pcm", data: pcm }, [pcm]);
}

function draw() {
  // Image dont l'audio est en train d'être joué
  let best = null;
  while (frames.length && frames[0].start <= played) {
    const f = frames.shift();
    if (best) dropFrame(best);
    best = f;
  }
  if (best && best.bitmap) {
    if (canvas.width !== best.bitmap.width || canvas.height !== best.bitmap.height) {
      canvas.width = best.bitmap.width;
      canvas.height = best.bitmap.height;
    }
    ctx2d.drawImage(best.bitmap, 0, 0);
    if (current && current !== best) dropFrame(current);
    current = best;
  } else if (best) {
    // Pas encore décodée : on la garde pour le prochain affichage
    frames.unshift(best);
  }
  requestAnimationFrame(draw);
}

function dropFrame(f) {
  f.dropped = true;
  if (f.bitmap) {
    f.bitmap.close();
    f.bitmap = null;
  }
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
    case "interrupted":
      // Vider ce qui reste à jouer
      player.port.postMessage({ type: "flush" });
      played = written;
      frames.forEach(dropFrame);
      frames = [];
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
