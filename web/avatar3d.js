// Personnage 3D (VRM) : rendu three.js, animations de repos, bouche pilotée par la voix.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";

const MOUTH = ["aa", "ee", "ih", "oh", "ou"];

export class Avatar3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(22, 1, 0.1, 20);
    const key = new THREE.DirectionalLight(0xffffff, Math.PI * 0.9);
    key.position.set(0.6, 1.5, 2.0);
    this.scene.add(key);
    this.scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x40384a, 1.2));
    this.clock = new THREE.Clock();
    this.vrm = null;
    this.state = "waiting";
    this.mouthTarget = Object.fromEntries(MOUTH.map((k) => [k, 0]));
    this.mouth = Object.fromEntries(MOUTH.map((k) => [k, 0]));
    this.blink = { next: 2, t: -1 };
    this.headPose = { x: 0, y: 0, z: 0 };
    this.t = 0;
    new ResizeObserver(() => this._resize()).observe(canvas.parentElement);
    this._resize();
  }

  async load(url, onProgress) {
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await loader.loadAsync(url, (e) => onProgress && e.total && onProgress(e.loaded / e.total));
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error("Le fichier n'est pas un modèle VRM");
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    VRMUtils.rotateVRM0(vrm); // les modèles VRM 0.x regardent dans l'autre sens
    vrm.scene.traverse((o) => (o.frustumCulled = false));
    this.scene.add(vrm.scene);
    this.vrm = vrm;

    // Cadrage « plan buste » centré sur la tête
    vrm.scene.updateMatrixWorld(true);
    const head = vrm.humanoid.getNormalizedBoneNode("head").getWorldPosition(new THREE.Vector3());
    this.camera.position.set(0, head.y - 0.05, 1.9);
    this.camera.lookAt(0, head.y - 0.1, 0);
    if (vrm.lookAt) vrm.lookAt.target = this.camera; // regarde l'utilisateur
    this._restPose();
  }

  _bone(name) {
    return this.vrm.humanoid.getNormalizedBoneNode(name);
  }

  /** Rotation d'un os, exprimée comme pour un VRM 1.0 (personnage face à +Z).
   *  Les VRM 0.x sont tournés de 180° (rotateVRM0) : axes X et Z inversés. */
  _rotate(bone, x, y, z) {
    if (!bone) return;
    const s = this.vrm.meta?.metaVersion === "0" ? -1 : 1;
    bone.rotation.set(s * x, y, s * z);
  }

  _restPose() {
    // Le VRM est livré en T-pose : on baisse les bras le long du corps.
    const set = (name, x, y, z) => {
      this._rotate(this._bone(name), x, y, z);
    };
    set("leftUpperArm", 0, 0, -1.25);
    set("rightUpperArm", 0, 0, 1.25);
    set("leftLowerArm", 0, -0.25, -0.1);
    set("rightLowerArm", 0, 0.25, 0.1);
    set("leftHand", 0, 0, -0.1);
    set("rightHand", 0, 0, 0.1);
  }

  setState(state) {
    this.state = state;
  }

  /** weights : { aa, ee, ih, oh, ou } entre 0 et 1 */
  setMouth(weights) {
    for (const k of MOUTH) this.mouthTarget[k] = weights[k] || 0;
  }

  _resize() {
    const box = this.canvas.parentElement.getBoundingClientRect();
    this.renderer.setSize(box.width, box.height, false);
    this.camera.aspect = box.width / Math.max(1, box.height);
    this.camera.updateProjectionMatrix();
  }

  update() {
    const dt = Math.min(this.clock.getDelta(), 0.1);
    this.t += dt;
    const vrm = this.vrm;
    if (vrm) {
      const t = this.t;
      const em = vrm.expressionManager;

      // Respiration et léger balancement
      const spine = this._bone("spine");
      const chest = this._bone("chest") || this._bone("upperChest");
      this._rotate(spine, 0.02 * Math.sin(t * 1.3), 0.03 * Math.sin(t * 0.37), 0.015 * Math.sin(t * 0.53));
      this._rotate(chest, 0.015 * Math.sin(t * 1.3 + 0.6), 0, 0);

      // Tête : écoute (penchée), réflexion (regard vers le haut), parole (petits hochements)
      const target = { x: 0, y: 0, z: 0 };
      if (this.state === "user_speaking") {
        target.z = 0.1;
        target.x = 0.04;
      } else if (this.state === "thinking") {
        target.x = -0.08;
        target.y = 0.12;
      } else if (this.state === "bot_speaking") {
        target.x = 0.03 * Math.sin(t * 2.1);
        target.y = 0.05 * Math.sin(t * 0.9);
      }
      const k = Math.min(1, dt * 3);
      for (const a of ["x", "y", "z"]) this.headPose[a] += (target[a] - this.headPose[a]) * k;
      const head = this._bone("head");
      const neck = this._bone("neck");
      const idleX = 0.02 * Math.sin(t * 0.8);
      const idleY = 0.04 * Math.sin(t * 0.45);
      this._rotate(head, this.headPose.x + idleX, this.headPose.y + idleY, this.headPose.z);
      this._rotate(neck, 0.5 * idleX, 0.5 * idleY, 0);

      // Clignements aléatoires
      if (em) {
        const b = this.blink;
        if (b.t < 0 && t > b.next) b.t = 0;
        let blink = 0;
        if (b.t >= 0) {
          b.t += dt;
          blink = Math.sin(Math.min(1, b.t / 0.16) * Math.PI);
          if (b.t > 0.16) {
            b.t = -1;
            b.next = t + 1.5 + Math.random() * 4;
          }
        }
        em.setValue("blink", blink);

        // Bouche : lissage vers la cible
        const km = Math.min(1, dt * 22);
        for (const v of MOUTH) {
          this.mouth[v] += (this.mouthTarget[v] - this.mouth[v]) * km;
          em.setValue(v, this.mouth[v]);
        }
        // Léger sourire au repos
        em.setValue("relaxed", this.state === "thinking" ? 0 : 0.25);
      }
      vrm.update(dt);
    }
    this.renderer.render(this.scene, this.camera);
  }
}

// ---------- Visèmes à partir du texte (français) ----------

// Graphèmes -> forme de bouche, du plus long au plus court.
const RULES = [
  ["eau", "oh"], ["au", "oh"], ["ou", "ou"], ["où", "ou"], ["oi", "aa"], ["oy", "aa"],
  ["ai", "ee"], ["ei", "ee"], ["ain", "ee"], ["ein", "ee"], ["in", "ee"], ["im", "ee"],
  ["an", "aa"], ["am", "aa"], ["en", "aa"], ["em", "aa"], ["on", "oh"], ["om", "oh"],
  ["un", "ou"], ["eu", "ou"], ["œu", "ou"],
  ["a", "aa"], ["à", "aa"], ["â", "aa"], ["e", "ee"], ["é", "ee"], ["è", "ee"], ["ê", "ee"], ["ë", "ee"],
  ["i", "ih"], ["î", "ih"], ["ï", "ih"], ["y", "ih"], ["o", "oh"], ["ô", "oh"], ["u", "ou"], ["ù", "ou"], ["û", "ou"],
];

/** Suite des formes de bouche d'un mot français, ex. « bonjour » -> ["oh", "ou"]. */
export function wordVisemes(word) {
  let w = word.toLowerCase().replace(/[^a-zàâäéèêëîïôöùûüÿœç]/g, "");
  if (w.length > 2 && w.endsWith("e")) w = w.slice(0, -1); // e muet final
  if (w.length > 3 && /(es|ent)$/.test(w)) w = w.replace(/(es|ent)$/, "");
  const out = [];
  let i = 0;
  while (i < w.length) {
    const rule = RULES.find(([g]) => w.startsWith(g, i));
    if (rule) {
      out.push(rule[1]);
      i += rule[0].length;
    } else i += 1;
  }
  return out.length ? out : ["aa"];
}
