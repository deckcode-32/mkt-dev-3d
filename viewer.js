import * as THREE from 'three';
import { OrbitControls } from './vendor/controls/OrbitControls.js';
import { ThreeMFLoader } from './vendor/loaders/3MFLoader.js';

const MODEL_URL = './queremos_token_3d_corrigido.3mf';

// Friendly metadata for the 11 exported volumes (matching build_plaque_3mf.py)
const PART_CATALOG = [
  { key: '01_Base_e_Borda_Azul',           label: '01. Base e Borda',           color: '#156EC4', zRange: '0,0 – 6,4 mm' },
  { key: '02_Preto_Contornos_Detalhes',    label: '02. Contornos, Olhos e Óculos', color: '#18181A', zRange: '2,4 – 5,6 mm' },
  { key: '03_Branco_Texto_Olhos_Dentes',   label: '03. QUEREMOS, Olhos e Dentes',  color: '#F5F3EF', zRange: '2,4 – 6,0 mm' },
  { key: '04_Amarelo_Token_Moedas_Brinco', label: '04. TOKEN!, Moedas e Brinco',   color: '#F5C518', zRange: '2,4 – 6,0 mm' },
  { key: '05_Pele_Media',                  label: '05. Pele Média (3 pers.)',      color: '#D88E5E', zRange: '2,4 – 4,6 mm' },
  { key: '06_Pele_Clara',                  label: '06. Pele Clara (1 pers.)',      color: '#F2C5AA', zRange: '2,4 – 4,6 mm' },
  { key: '07_Marrom_Cabelo',               label: '07. Cabelos Castanhos',         color: '#5E3A2A', zRange: '2,4 – 4,8 mm' },
  { key: '08_Cinza_Roupas_Fones',          label: '08. Roupas e Fones de Ouvido',  color: '#3B3D42', zRange: '2,4 – 4,6 mm' },
  { key: '09_Bege_Camisa',                 label: '09. Camisa Bege',               color: '#DFCCB0', zRange: '2,4 – 4,2 mm' },
  { key: '10_Coral_Bocas_Labios',          label: '10. Línguas e Lábios',          color: '#D85258', zRange: '2,4 – 4,8 mm' },
  { key: '11_Bronze_Moedas',               label: '11. Borda Serrilhada Moedas',   color: '#CC9668', zRange: '2,4 – 4,6 mm' },
];

const LAYER_NOTES = [
  { maxZ: 2.4, text: 'Base azul sólida plana (sem suportes, 12 camadas)' },
  { maxZ: 3.4, text: 'Sulcos faciais, linhas dos olhos, cavidades da boca e golas' },
  { maxZ: 4.0, text: 'Roupas escuras, línguas e base das moedas AI' },
  { maxZ: 4.2, text: 'Cabelos base, barbas, camisa bege e contorno QUEREMOS TOKEN!' },
  { maxZ: 4.4, text: 'Dentes brancos, nuvens de vapor e traços de movimento' },
  { maxZ: 4.6, text: 'Rostos, esclera dos olhos, fones de ouvido e bordas bronze' },
  { maxZ: 4.8, text: 'Cachos castanhos em relevo e lábios sorrindo' },
  { maxZ: 5.0, text: 'Todas as 8 pupilas/íris e 8 sobrancelhas em relevo' },
  { maxZ: 5.2, text: 'Moedas AI (com recorte AI), piercing nasal e brinco dourado' },
  { maxZ: 5.6, text: 'Armações dos óculos em destaque (+1,0 mm sobre o rosto)' },
  { maxZ: 6.0, text: 'Letras QUEREMOS (branco) e TOKEN! (amarelo)' },
  { maxZ: 6.4, text: 'Topo chanfrado da moldura azul (camada final 32/32)' },
];

// DOM elements
const container = document.getElementById('canvas-container');
const overlay = document.getElementById('viewport-overlay');
const overlayText = document.getElementById('overlay-text');
const partsListEl = document.getElementById('parts-list');
const layerSlider = document.getElementById('layer-slider');
const layerReadout = document.getElementById('layer-readout');
const layerDesc = document.getElementById('layer-desc');
const playBtn = document.getElementById('btn-play-layers');
const btnModeColor = document.getElementById('btn-mode-color');
const btnModeGrey = document.getElementById('btn-mode-grey');
const chkWireframe = document.getElementById('chk-wireframe');
const chkBed = document.getElementById('chk-bed');
const btnShowAll = document.getElementById('btn-show-all');
const sidebarEl = document.getElementById('inspector-sidebar');
const mobileToggle = document.getElementById('btn-mobile-panel');

// Scene & Renderer
const scene = new THREE.Scene();
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.localClippingEnabled = true;
container.appendChild(renderer.domElement);

// Camera (plaque lies flat on X-Z plane in Three.js after rotating -90 deg X so Z_cad -> Y_world!)
const camera = new THREE.PerspectiveCamera(34, container.clientWidth / container.clientHeight, 1, 2000);
camera.position.set(0, 320, 265);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 45;
controls.maxDistance = 720;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 3, 14);
controls.update();

// Studio 3-point lighting optimized to reveal fine 0.4 mm physical reliefs
const hemiLight = new THREE.HemisphereLight(0xf6f8fc, 0x262c36, 0.9);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 1.55);
keyLight.position.set(-140, 230, 145);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 60;
keyLight.shadow.camera.far = 600;
keyLight.shadow.camera.left = -150;
keyLight.shadow.camera.right = 150;
keyLight.shadow.camera.top = 150;
keyLight.shadow.camera.bottom = -150;
keyLight.shadow.bias = -0.0004;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0xd8e8ff, 0.55);
rimLight.position.set(170, 120, -160);
scene.add(rimLight);

// 256 x 256 mm Bambu-style build plate visual reference on Y = 0
const bedGroup = new THREE.Group();
const bedPlateGeo = new THREE.PlaneGeometry(256, 256);
const bedPlateMat = new THREE.MeshStandardMaterial({
  color: 0x1a1e24,
  roughness: 0.85,
  metalness: 0.1,
});
const bedPlate = new THREE.Mesh(bedPlateGeo, bedPlateMat);
bedPlate.rotation.x = -Math.PI / 2;
bedPlate.position.y = -0.08;
bedPlate.receiveShadow = true;
bedGroup.add(bedPlate);

const bedGrid = new THREE.GridHelper(256, 16, 0x323a46, 0x242a33);
bedGrid.position.y = -0.04;
bedGroup.add(bedGrid);

// Subtle border outline of 256x256 build plate
const bedEdges = new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(256, 0.2, 256)),
  new THREE.LineBasicMaterial({ color: 0x3b4454 })
);
bedEdges.position.y = -0.1;
bedGroup.add(bedEdges);
scene.add(bedGroup);

// Clipping plane in World Y (= CAD Z height, since plaque is rotated -90 deg around X)
const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 6.5);

// State
const loadedParts = []; // { mesh, colorMat, greyMat, meta, checkboxEl, rowEl }
let viewMode = 'color'; // 'color' | 'grey'
let wireframeOn = false;
let isPlaying = false;
let playZ = 0.2;
let lastFrameTime = performance.now();

// Smooth camera animation state
let camAnim = null;

function animateCameraTo(pos, target, durationMs = 520) {
  camAnim = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...pos),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(...target),
    startTime: performance.now(),
    duration: durationMs,
  };
}

// Camera presets (World coordinates: X = right, Y = CAD Z up, Z = -CAD Y down)
// Note: CAD Y in [-105, +105] maps via rotX(-90°) to World Z in [+105 (bottom/faces), -105 (top/QUEREMOS)]!
const CAMERA_PRESETS = {
  iso:   { pos: [0, 320, 265],   target: [0, 3, 14] },
  front: { pos: [0, 415, 16],    target: [0, 3, 10] },
  faces: { pos: [0, 178, 152],   target: [0, 4, 52] },
  side:  { pos: [305, 62, 55],   target: [0, 3.2, 4] },
};

document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const presetKey = btn.dataset.cam;
    const preset = CAMERA_PRESETS[presetKey];
    if (!preset) return;
    document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    animateCameraTo(preset.pos, preset.target);
  });
});

// Stop camera preset lerp if user starts manual orbit
controls.addEventListener('start', () => {
  camAnim = null;
});

function setLayerZ(zVal) {
  const clamped = Math.max(0.2, Math.min(6.4, Math.round(zVal * 5) / 5));
  clipPlane.constant = clamped + 0.02;
  layerSlider.value = clamped.toFixed(1);
  const layerNum = Math.round(clamped / 0.2);
  layerReadout.textContent = `Z = ${clamped.toFixed(2).replace('.', ',')} mm · Camada ${layerNum}/32`;
  const note = LAYER_NOTES.find((n) => clamped <= n.maxZ + 1e-4) || LAYER_NOTES[LAYER_NOTES.length - 1];
  layerDesc.textContent = note.text;
}

layerSlider.addEventListener('input', (e) => {
  if (isPlaying) togglePlay(false);
  setLayerZ(parseFloat(e.target.value));
});

document.querySelectorAll('.chip-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (isPlaying) togglePlay(false);
    setLayerZ(parseFloat(btn.dataset.z));
  });
});

function togglePlay(forceState) {
  isPlaying = typeof forceState === 'boolean' ? forceState : !isPlaying;
  playBtn.textContent = isPlaying ? 'Pausar' : 'Animar';
  playBtn.classList.toggle('playing', isPlaying);
  if (isPlaying) {
    const cur = parseFloat(layerSlider.value);
    playZ = cur >= 6.35 ? 0.2 : cur;
  }
}

playBtn.addEventListener('click', () => togglePlay());

function applyViewMode() {
  btnModeColor.classList.toggle('active', viewMode === 'color');
  btnModeGrey.classList.toggle('active', viewMode === 'grey');

  // Enhance raking directional light in grey monochrome slicer mode so physical cuts pop clearly
  if (viewMode === 'grey') {
    keyLight.intensity = 1.95;
    keyLight.position.set(-165, 165, 130);
    hemiLight.intensity = 0.65;
  } else {
    keyLight.intensity = 1.55;
    keyLight.position.set(-140, 230, 145);
    hemiLight.intensity = 0.9;
  }

  for (const p of loadedParts) {
    const mat = viewMode === 'grey' ? p.greyMat : p.colorMat;
    mat.wireframe = wireframeOn;
    p.mesh.material = mat;
  }
}

btnModeColor.addEventListener('click', () => {
  viewMode = 'color';
  applyViewMode();
});

btnModeGrey.addEventListener('click', () => {
  viewMode = 'grey';
  applyViewMode();
});

chkWireframe.addEventListener('change', () => {
  wireframeOn = chkWireframe.checked;
  applyViewMode();
});

chkBed.addEventListener('change', () => {
  bedGroup.visible = chkBed.checked;
});

btnShowAll.addEventListener('click', () => {
  for (const p of loadedParts) {
    p.mesh.visible = true;
    p.checkboxEl.checked = true;
    p.rowEl.classList.remove('muted');
  }
});

if (mobileToggle) {
  mobileToggle.addEventListener('click', () => {
    sidebarEl.classList.toggle('open');
  });
}

// Load the corrected 3MF directly
const loader = new ThreeMFLoader();
overlayText.textContent = 'Carregando queremos_token_3d_corrigido.3mf (1,11 MB)...';

loader.load(
  MODEL_URL,
  (object3d) => {
    // Rotate plaque from CAD Z-up to Three.js Y-up:
    // CAD (X, Y, Z) -> Three (X, Z, -Y), so back sits flat on Y = 0 and front faces +Y!
    const rootGroup = new THREE.Group();
    object3d.rotation.x = -Math.PI / 2;
    rootGroup.add(object3d);

    const meshes = [];
    object3d.traverse((child) => {
      if (child.isMesh) {
        meshes.push(child);
      }
    });

    // Sort meshes to match PART_CATALOG order by material name
    meshes.sort((a, b) => {
      const na = (a.material && a.material.name) || '';
      const nb = (b.material && b.material.name) || '';
      return na.localeCompare(nb);
    });

    partsListEl.innerHTML = '';

    meshes.forEach((mesh, idx) => {
      mesh.geometry.computeVertexNormals();
      mesh.castShadow = true;
      mesh.receiveShadow = true;

      const rawName = (mesh.material && mesh.material.name) || `Parte ${idx + 1}`;
      const catalogMatch = PART_CATALOG.find((c) => c.key === rawName) || {
        key: rawName,
        label: rawName,
        color: mesh.material && mesh.material.color ? `#${mesh.material.color.getHexString()}` : '#999999',
        zRange: '2,4 – 6,4 mm',
      };

      const baseColor = new THREE.Color(catalogMatch.color);
      const colorMat = new THREE.MeshStandardMaterial({
        color: baseColor,
        roughness: 0.46,
        metalness: 0.03,
        side: THREE.DoubleSide,
        clippingPlanes: [clipPlane],
        clipShadows: true,
      });

      const greyMat = new THREE.MeshStandardMaterial({
        color: 0xbac0ca,
        roughness: 0.56,
        metalness: 0.05,
        side: THREE.DoubleSide,
        clippingPlanes: [clipPlane],
        clipShadows: true,
      });

      mesh.material = colorMat;

      // Build UI row
      const row = document.createElement('div');
      row.className = 'part-item';

      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = true;
      cb.id = `part-cb-${idx}`;
      cb.setAttribute('aria-label', `Alternar visibilidade de ${catalogMatch.label}`);

      const swatch = document.createElement('span');
      swatch.className = 'part-swatch';
      swatch.style.backgroundColor = catalogMatch.color;

      const info = document.createElement('label');
      info.className = 'part-info';
      info.htmlFor = cb.id;
      info.style.cursor = 'pointer';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'part-name';
      nameSpan.textContent = catalogMatch.label;

      const zSpan = document.createElement('span');
      zSpan.className = 'part-z';
      zSpan.textContent = catalogMatch.zRange;

      info.append(nameSpan, zSpan);

      const soloBtn = document.createElement('button');
      soloBtn.type = 'button';
      soloBtn.className = 'solo-btn';
      soloBtn.textContent = 'Isolar';

      const entry = { mesh, colorMat, greyMat, meta: catalogMatch, checkboxEl: cb, rowEl: row };
      loadedParts.push(entry);

      cb.addEventListener('change', () => {
        mesh.visible = cb.checked;
        row.classList.toggle('muted', !cb.checked);
      });

      soloBtn.addEventListener('click', () => {
        const onlyThisVisible = loadedParts.every((p) => (p === entry ? p.mesh.visible : !p.mesh.visible));
        for (const p of loadedParts) {
          const vis = onlyThisVisible ? true : p === entry;
          p.mesh.visible = vis;
          p.checkboxEl.checked = vis;
          p.rowEl.classList.toggle('muted', !vis);
        }
      });

      row.append(cb, swatch, info, soloBtn);
      partsListEl.appendChild(row);
    });

    scene.add(rootGroup);
    setLayerZ(6.4);
    applyViewMode();
    overlay.classList.add('hidden');
  },
  (xhr) => {
    if (xhr.total > 0) {
      const pct = Math.round((xhr.loaded / xhr.total) * 100);
      overlayText.textContent = `Carregando modelo 3D... ${pct}%`;
    }
  },
  (err) => {
    console.error('Erro ao carregar .3mf:', err);
    overlayText.textContent = 'Erro ao carregar queremos_token_3d_corrigido.3mf. Verifique se o servidor HTTP está ativo.';
  }
);

// Resize handling
window.addEventListener('resize', () => {
  const w = container.clientWidth;
  const h = container.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

// Animation Loop
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastFrameTime) / 1000);
  lastFrameTime = now;

  if (camAnim) {
    const t = Math.min(1, (now - camAnim.startTime) / camAnim.duration);
    const ease = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (t >= 1) camAnim = null;
  }

  if (isPlaying) {
    playZ += dt * 1.15;
    if (playZ >= 6.4) {
      playZ = 6.4;
      setLayerZ(playZ);
      togglePlay(false);
    } else {
      setLayerZ(playZ);
    }
  }

  controls.update();
  renderer.render(scene, camera);
}

requestAnimationFrame(animate);
