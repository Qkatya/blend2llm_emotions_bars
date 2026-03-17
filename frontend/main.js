  import { Chart, registerables } from 'chart.js';
import { io } from 'https://esm.sh/socket.io-client@4.8.1';

Chart.register(...registerables);

const SOCKET_URL = import.meta.env.VITE_SOCKET_URL ?? 'http://localhost:8181';

const VIDEO_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const WEBCAM_TIMEOUT_MS = 15000;
const API_BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:3000';

// Server sends { blendshapes: [ 0, 0.1, 0, ... ] } — one number per index. This is the index → name order.
const BLENDSHAPE_NAMES_BY_INDEX = [
  '_neutral',
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
];

const CHOSEN_BLENDSHAPES = [
  'mouthSmileRight',
  'jawOpen',
  'eyeBlinkRight',
  'mouthPucker',
  'mouthRight',
  'cheekPuff',
];
const HIGHLIGHT_BLENDSHAPES = new Set(CHOSEN_BLENDSHAPES);

const ANALYZE_INTERVAL_MS = 1000;

const video = document.getElementById('video');
const videoPlaceholder = document.getElementById('video-placeholder');
const blendshapesCameraEl = document.getElementById('blendshapes-camera');
const blendshapesWebSocketEl = document.getElementById('blendshapes-websocket');
const chosenBarsEl = document.getElementById('chosen-bars');
const sourceCameraRadio = document.querySelector('input[name="blendshape-source"][value="camera"]');
const sourceWebSocketRadio = document.querySelector('input[name="blendshape-source"][value="websocket"]');
const chartCanvas = document.getElementById('chart');
const chartPlaceholder = document.getElementById('chart-placeholder');
const outputErrorEl = document.getElementById('output-error');
const apiRequestEl = document.getElementById('api-request');
const apiResponseEl = document.getElementById('api-response');

let faceLandmarker = null;
let lastVideoTime = -1;
let latestBlendshapes = null;
let latestWebSocketBlendshapes = null;
let blendshapeSource = 'camera'; // 'camera' | 'websocket'
let requestInFlight = false;
let chart = null;
let socket = null;
let websocketHintShown = false;
let lastWebSocketRenderTime = 0;
const WEBSOCKET_RENDER_THROTTLE_MS = 100;
let websocketRenderScheduled = false;

function blendshapesToObject(faceBlendshapes) {
  if (!faceBlendshapes || !faceBlendshapes.length) return null;
  const first = faceBlendshapes[0];
  if (!first) return null;
  const obj = {};
  const categories = first.categories || first;
  if (Array.isArray(categories)) {
    for (const c of categories) {
      const name = c.categoryName ?? c.name;
      const score = c.score ?? c.value;
      if (name != null && typeof score === 'number') obj[name] = score;
    }
  } else if (categories && typeof categories === 'object') {
    for (const [name, value] of Object.entries(categories)) {
      if (typeof value === 'number') obj[name] = value;
    }
  }
  return Object.keys(obj).length ? obj : null;
}

function renderBlendshapesIntoList(obj, listEl) {
  if (!listEl) return;
  if (!obj) {
    listEl.innerHTML = '<span class="muted">No data yet</span>';
    return;
  }
  const entries = Object.entries(obj).sort((a, b) => a[0].localeCompare(b[0]));
  listEl.innerHTML = entries
    .map(([name, value]) => {
      const highlight = HIGHLIGHT_BLENDSHAPES.has(name) ? ' row--highlight' : '';
      return `<div class="row${highlight}"><span class="name">${name}</span><span>${value.toFixed(3)}</span></div>`;
    })
    .join('');
}

function getBlendshapesForApi() {
  return blendshapeSource === 'camera' ? latestBlendshapes : latestWebSocketBlendshapes;
}

function renderChosenBarsFromSource() {
  renderChosenBars(latestBlendshapes, latestWebSocketBlendshapes);
}

function renderChosenBars(cameraObj, websocketObj) {
  if (!chosenBarsEl) return;
  const hasAny = cameraObj || websocketObj;
  if (!hasAny) {
    chosenBarsEl.innerHTML = '<span class="muted">No data from camera or Q yet</span>';
    return;
  }
  chosenBarsEl.innerHTML = CHOSEN_BLENDSHAPES.map((name) => {
    const cameraVal = cameraObj?.[name] ?? 0;
    const wsVal = websocketObj?.[name] ?? 0;
    const cameraPct = Math.round(cameraVal * 100);
    const wsPct = Math.round(wsVal * 100);
    return `
      <div class="chosen-bar-row">
        <span class="chosen-bar-label">${name}</span>
        <div class="chosen-bar-group">
          <div class="chosen-bar-item">
            <span class="chosen-bar-sourcelabel">Camera</span>
            <div class="chosen-bar-track chosen-bar-track--camera">
              <div class="chosen-bar-fill" style="width: ${cameraPct}%"></div>
            </div>
            <span class="chosen-bar-value">${cameraVal.toFixed(2)}</span>
          </div>
          <div class="chosen-bar-item">
            <span class="chosen-bar-sourcelabel">Q</span>
            <div class="chosen-bar-track chosen-bar-track--websocket">
              <div class="chosen-bar-fill" style="width: ${wsPct}%"></div>
            </div>
            <span class="chosen-bar-value">${wsVal.toFixed(2)}</span>
          </div>
        </div>
      </div>`;
  }).join('');
}

function showOutputError(message) {
  outputErrorEl.textContent = message;
  outputErrorEl.classList.remove('hidden');
}

function clearOutputError() {
  outputErrorEl.textContent = '';
  outputErrorEl.classList.add('hidden');
}

function updateChart(emotions) {
  if (!emotions) return;
  clearOutputError();
  chartPlaceholder.classList.add('hidden');
  const data = [
    emotions.angry ?? 0,
    emotions.doubt ?? 0,
    emotions.happy ?? 0,
    emotions.fear ?? 0,
    emotions.neutral ?? 0,
    emotions.surprise ?? 0,
  ];
  const labels = ['Angry', 'In doubt', 'Happy', 'Fear', 'Neutral', 'Surprise'];
  if (!chart) {
    chart = new Chart(chartCanvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'Emotion %',
            data,
            backgroundColor: [
              'rgba(220, 80, 60, 0.8)',
              'rgba(100, 120, 200, 0.8)',
              'rgba(80, 180, 100, 0.8)',
              'rgba(180, 120, 60, 0.8)',
              'rgba(140, 140, 140, 0.8)',
              'rgba(160, 80, 200, 0.8)',
            ],
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 0,
            max: 100,
            title: { display: true, text: 'Percentage' },
          },
        },
      },
    });
  } else {
    chart.data.datasets[0].data = data;
    chart.update('none');
  }
}

async function sendToApi(blendshapes) {
  if (requestInFlight || !blendshapes) return;
  requestInFlight = true;
  const payload = { blendshapes };
  apiRequestEl.textContent = JSON.stringify(payload, null, 2);
  apiResponseEl.textContent = '…';
  try {
    const res = await fetch(`${API_BASE}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    let data;
    try {
      data = await res.json();
    } catch {
      data = { error: `Server returned ${res.status}` };
    }
    apiResponseEl.textContent = JSON.stringify(data, null, 2);
    if (res.ok && data.angry != null && data.doubt != null && data.happy != null && data.fear != null && data.neutral != null && data.surprise != null) {
      updateChart(data);
    } else {
      const msg = data?.error || (res.ok ? 'Invalid response shape' : `Request failed (${res.status})`);
      showOutputError(`Analysis failed: ${msg}`);
    }
  } catch (e) {
    apiResponseEl.textContent = `Error: ${e.message}`;
    showOutputError(`Request failed: ${e.message}. Is the server running on port 3000?`);
  } finally {
    requestInFlight = false;
  }
}

async function loadMediaPipeVision() {
  const mod = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');
  const vision = mod.default ?? mod;
  return {
    FaceLandmarker: vision.FaceLandmarker ?? mod.FaceLandmarker,
    FilesetResolver: vision.FilesetResolver ?? mod.FilesetResolver,
  };
}

async function initFaceLandmarker() {
  const { FaceLandmarker: FL, FilesetResolver: FS } = await loadMediaPipeVision();
  const vision = await FS.forVisionTasks(WASM_URL);
  faceLandmarker = await FL.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: VIDEO_MODEL_URL,
    },
    outputFaceBlendshapes: true,
    runningMode: 'VIDEO',
    numFaces: 1,
  });
}

function getUserMediaWithTimeout(constraints, timeoutMs) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error('Camera request timed out. Check that a camera is connected and allow access when prompted.'));
    }, timeoutMs);
    navigator.mediaDevices.getUserMedia(constraints).then(
      (stream) => {
        clearTimeout(timer);
        resolve(stream);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

async function initWebcam() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Camera not supported in this browser. Use HTTPS or localhost.');
  }
  const stream = await getUserMediaWithTimeout(
    { video: { width: 640, height: 480 } },
    WEBCAM_TIMEOUT_MS
  );
  video.srcObject = stream;
  await video.play();
  videoPlaceholder.classList.add('hidden');
}

function detectFrame() {
  if (!faceLandmarker || video.readyState < 2) {
    requestAnimationFrame(detectFrame);
    return;
  }
  if (video.currentTime !== lastVideoTime) {
    const result = faceLandmarker.detectForVideo(video, performance.now());
    if (result.faceBlendshapes && result.faceBlendshapes.length) {
      latestBlendshapes = blendshapesToObject(result.faceBlendshapes);
      renderBlendshapesIntoList(latestBlendshapes, blendshapesCameraEl);
      renderChosenBarsFromSource();
    }
    lastVideoTime = video.currentTime;
  }
  requestAnimationFrame(detectFrame);
}

function startAnalysisPolling() {
  setInterval(() => {
    const payload = getBlendshapesForApi();
    if (payload) sendToApi(payload);
  }, ANALYZE_INTERVAL_MS);
}

/** Convert array of numbers (by index) to { name: value }. Uses BLENDSHAPE_NAMES_BY_INDEX. */
function blendshapeNumberArrayToObject(numArray) {
  if (!numArray || !Array.isArray(numArray) || numArray.length === 0) return null;
  if (typeof numArray[0] !== 'number') return null;
  const obj = {};
  const len = Math.min(numArray.length, BLENDSHAPE_NAMES_BY_INDEX.length);
  for (let i = 0; i < len; i++) {
    const name = BLENDSHAPE_NAMES_BY_INDEX[i];
    const value = Number(numArray[i]);
    if (name && !Number.isNaN(value)) obj[name] = value;
  }
  return Object.keys(obj).length ? obj : null;
}

function blendshapeArrayToObject(blendshapeArray) {
  if (!blendshapeArray || !Array.isArray(blendshapeArray)) return null;
  const first = blendshapeArray[0];
  if (typeof first === 'number') return blendshapeNumberArrayToObject(blendshapeArray);
  const obj = {};
  for (const item of blendshapeArray) {
    if (item && typeof item === 'object') {
      const name = item.categoryName ?? item.name;
      const score = item.score ?? item.value;
      if (name != null && typeof score === 'number') obj[name] = score;
    }
  }
  return Object.keys(obj).length ? obj : null;
}

function normalizeBlendshapesToObject(input) {
  if (!input) return null;
  // Already a plain object { name: number, ... }
  if (Array.isArray(input)) return blendshapeArrayToObject(input);
  if (typeof input === 'object' && !Array.isArray(input)) {
    const obj = {};
    for (const [key, val] of Object.entries(input)) {
      if (typeof val === 'number') obj[key] = val;
    }
    return Object.keys(obj).length ? obj : null;
  }
  return null;
}

function flushWebSocketRender() {
  websocketRenderScheduled = false;
  lastWebSocketRenderTime = Date.now();
  if (latestWebSocketBlendshapes) {
    renderBlendshapesIntoList(latestWebSocketBlendshapes, blendshapesWebSocketEl);
    renderChosenBarsFromSource();
  }
}

const BLENDSHAPE_KEY_PATTERN = /eye|mouth|jaw|brow|cheek|nose|lip|squint|puff|frown|smile|pucker|open|blink|look|press|sad|happy|fear|angry/;

function looksLikeBlendshapes(obj) {
  if (!obj || typeof obj !== 'object') return false;
  return Object.keys(obj).some((k) => BLENDSHAPE_KEY_PATTERN.test(k));
}

const MOUTH_SMILE_BLENDSHAPES = ['mouthSmileLeft', 'mouthSmileRight'];
const MOUTH_SMILE_DIVISOR = 3;
const MOUTH_RIGHT_DIVISOR = 2;
const JAW_OPEN_DIVISOR = 3;

function applyWebSocketBlendshapes(obj) {
  if (!obj) return;
  const scaled = { ...obj };
  for (const name of MOUTH_SMILE_BLENDSHAPES) {
    if (name in scaled && typeof scaled[name] === 'number') {
      scaled[name] = scaled[name] / MOUTH_SMILE_DIVISOR;
    }
  }
  if ('mouthRight' in scaled && typeof scaled.mouthRight === 'number') {
    scaled.mouthRight = scaled.mouthRight / MOUTH_RIGHT_DIVISOR;
  }
  if ('jawOpen' in scaled && typeof scaled.jawOpen === 'number') {
    scaled.jawOpen = scaled.jawOpen / JAW_OPEN_DIVISOR;
  }
  latestWebSocketBlendshapes = scaled;
  updateWebSocketStatus('connected', null);
  const now = Date.now();
  if (now - lastWebSocketRenderTime >= WEBSOCKET_RENDER_THROTTLE_MS) {
    lastWebSocketRenderTime = now;
    renderBlendshapesIntoList(latestWebSocketBlendshapes, blendshapesWebSocketEl);
    renderChosenBarsFromSource();
  } else if (!websocketRenderScheduled) {
    websocketRenderScheduled = true;
    setTimeout(flushWebSocketRender, WEBSOCKET_RENDER_THROTTLE_MS - (now - lastWebSocketRenderTime));
  }
}

function showWebSocketExpectsBlendshapes(receivedKeys) {
  if (!blendshapesWebSocketEl || websocketHintShown) return;
  websocketHintShown = true;
  const keyList = receivedKeys?.length ? ` (received: ${receivedKeys.slice(0, 8).join(', ')}${receivedKeys.length > 8 ? '…' : ''})` : '';
  blendshapesWebSocketEl.innerHTML = `
    <span class="muted websocket-hint">
      This app expects <strong>blendshapes</strong>, not sensor data like acc_x, acc_y.${keyList}
    </span>
    <p class="websocket-format">Emit event <code>blendshapes_data</code> with payload:</p>
    <pre class="websocket-format-pre">{
  "blendshapes": [ 0, 0.1, 0, … ]  // 52 numbers, index = BLENDSHAPE_NAMES_BY_INDEX
}</pre>
    <p class="websocket-format">Or object: <code>{ "blendshapes": { "jawOpen": 0.2, "mouthSmileRight": 0.5, … } }</code></p>
  `;
}

function processBlendshapeMessage(data) {
  let obj = null;
  if (data && typeof data === 'object') {
    if (Array.isArray(data.blendshapes)) {
      obj = blendshapeArrayToObject(data.blendshapes);
    } else if (data.blendshapes && typeof data.blendshapes === 'object' && !Array.isArray(data.blendshapes)) {
      obj = normalizeBlendshapesToObject(data.blendshapes);
    } else {
      const raw = normalizeBlendshapesToObject(data);
      if (raw && looksLikeBlendshapes(raw)) obj = raw;
    }
  }
  if (obj) {
    applyWebSocketBlendshapes(obj);
  } else if (data && typeof data === 'object') {
    showWebSocketExpectsBlendshapes(Object.keys(data));
  }
}

function updateWebSocketStatus(status, errorMsg) {
  const statusEl = document.getElementById('websocket-status');
  if (!statusEl) return;
  statusEl.textContent = status === 'connected' ? 'Connected' : status === 'error' ? `Error: ${errorMsg || 'unknown'}` : 'Disconnected';
  statusEl.className = 'websocket-status websocket-status--' + status;
}

function initSocket() {
  socket = io(SOCKET_URL, {
    transports: ['websocket'],
    reconnection: true,
    reconnectionDelay: 10000,
  });
  socket.on('blendshapes_data', (data) => {
    console.log('[WebSocket] blendshapes_data received', data);
    processBlendshapeMessage(data);
  });
  socket.onAny((eventName, ...args) => {
    if (eventName !== 'blendshapes_data') {
      console.log('[WebSocket] event:', eventName, args);
    }
    const payload = args[0];
    if (eventName !== 'blendshapes_data' && payload != null) {
      let obj = null;
      if (payload?.blendshapes != null) {
        obj = normalizeBlendshapesToObject(payload.blendshapes);
      } else {
        const raw = normalizeBlendshapesToObject(payload);
        if (raw && looksLikeBlendshapes(raw)) obj = raw;
      }
      if (obj) applyWebSocketBlendshapes(obj);
      else if (typeof payload === 'object') showWebSocketExpectsBlendshapes(Object.keys(payload));
    }
  });
  socket.on('connect', () => {
    updateWebSocketStatus('connected', null);
    if (blendshapesWebSocketEl && latestWebSocketBlendshapes == null) {
      blendshapesWebSocketEl.innerHTML = '<span class="muted">Connected. Waiting for data…</span>';
    }
  });
  socket.on('disconnect', (reason) => {
    updateWebSocketStatus('disconnected', null);
    if (blendshapesWebSocketEl && latestWebSocketBlendshapes == null) {
      blendshapesWebSocketEl.innerHTML = '<span class="muted">Disconnected. Reconnecting…</span>';
    }
  });
  socket.on('connect_error', (err) => {
    updateWebSocketStatus('error', err.message || 'Connection failed');
    if (blendshapesWebSocketEl && latestWebSocketBlendshapes == null) {
      blendshapesWebSocketEl.innerHTML = '<span class="muted">Cannot connect to ' + SOCKET_URL + '. Is the server running?</span>';
    }
  });
}

function setupSourceToggle() {
  if (sourceCameraRadio) {
    sourceCameraRadio.addEventListener('change', () => {
      blendshapeSource = 'camera';
      renderChosenBarsFromSource();
    });
  }
  if (sourceWebSocketRadio) {
    sourceWebSocketRadio.addEventListener('change', () => {
      blendshapeSource = 'websocket';
      renderChosenBarsFromSource();
    });
  }
}

async function main() {
  renderBlendshapesIntoList(null, blendshapesCameraEl);
  blendshapesWebSocketEl.innerHTML = '<span class="muted">Connecting…</span>';
  renderChosenBars(null, null);
  setupSourceToggle();
  initSocket();

  videoPlaceholder.textContent = 'Requesting camera… (allow when prompted)';
  try {
    await initWebcam();
    blendshapesCameraEl.innerHTML = '<span class="muted">Loading face model…</span>';
    await initFaceLandmarker();
    renderBlendshapesIntoList(null, blendshapesCameraEl);
    renderChosenBarsFromSource();
    detectFrame();
    startAnalysisPolling();
  } catch (e) {
    console.error(e);
    videoPlaceholder.classList.remove('hidden');
    if (e.name === 'NotAllowedError' || e.message?.includes('Permission')) {
      videoPlaceholder.textContent = 'Camera access denied. Allow camera in your browser and refresh.';
    } else if (e.name === 'NotFoundError') {
      videoPlaceholder.textContent = 'No camera found. Connect a webcam and refresh.';
    } else {
      videoPlaceholder.textContent = `Error: ${e.message}`;
    }
  }
}

main();
