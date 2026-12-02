// AudioWorklets : capture micro (ré-échantillonnée en 24 kHz int16) et lecteur audio de l'avatar.

const TARGET_RATE = 24000;

class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.pos = 0; // position fractionnaire dans le flux d'entrée
    this.prev = 0;
    this.out = new Int16Array(1920); // 80 ms
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // Interpolation linéaire vers 24 kHz ; l'indice -1 désigne le dernier échantillon du bloc précédent.
    while (this.pos < ch.length - 1) {
      const i = Math.floor(this.pos);
      const frac = this.pos - i;
      const a = i < 0 ? this.prev : ch[i];
      const b = ch[i + 1];
      const s = Math.max(-1, Math.min(1, a + (b - a) * frac));
      this.out[this.n++] = s * 32767;
      if (this.n === this.out.length) {
        this.port.postMessage(this.out.buffer, [this.out.buffer]);
        this.out = new Int16Array(1920);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    this.prev = ch[ch.length - 1];
    return true;
  }
}

class AvatarPlayer extends AudioWorkletProcessor {
  // Tampon circulaire ; « played » = nombre d'échantillons du flux réellement joués,
  // utilisé par la page pour afficher l'image correspondant au son entendu.
  constructor() {
    super();
    this.buf = new Float32Array(TARGET_RATE * 4);
    this.read = 0; // index absolu
    this.write = 0; // index absolu
    this.started = false;
    this.startThreshold = 2880; // 120 ms de tampon avant de démarrer
    this.maxBuffered = 12000; // au-delà de 500 ms, on rattrape le retard
    this.lastReport = 0;
    this.sumSq = 0; // énergie du son joué depuis le dernier rapport (pour ouvrir la bouche)
    this.count = 0;
    this.port.onmessage = (e) => {
      const msg = e.data;
      if (msg.type === "pcm") {
        const pcm = new Int16Array(msg.data);
        for (let i = 0; i < pcm.length; i++) this.buf[(this.write + i) % this.buf.length] = pcm[i] / 32768;
        this.write += pcm.length;
        if (this.write - this.read > this.maxBuffered) this.read = this.write - this.startThreshold;
      } else if (msg.type === "flush") {
        this.read = this.write;
        this.started = false;
      }
    };
  }
  process(_, outputs) {
    const out = outputs[0][0];
    const avail = this.write - this.read;
    if (!this.started && avail >= this.startThreshold) this.started = true;
    if (this.started) {
      const n = Math.min(out.length, avail);
      for (let i = 0; i < n; i++) {
        const v = this.buf[(this.read + i) % this.buf.length];
        out[i] = v;
        this.sumSq += v * v;
      }
      for (let i = n; i < out.length; i++) out[i] = 0;
      this.read += n;
      if (n < out.length) this.started = false; // sous-alimentation : on re-remplit le tampon
    } else {
      out.fill(0);
    }
    this.count += out.length;
    if (currentTime - this.lastReport > 0.016) {
      this.lastReport = currentTime;
      const level = Math.sqrt(this.sumSq / Math.max(1, this.count));
      this.sumSq = 0;
      this.count = 0;
      this.port.postMessage({ played: this.read, buffered: this.write - this.read, level });
    }
    return true;
  }
}

registerProcessor("mic-capture", MicCapture);
registerProcessor("avatar-player", AvatarPlayer);
