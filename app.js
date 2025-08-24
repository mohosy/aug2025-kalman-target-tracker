const canvas = document.getElementById("trackCanvas");
const ctx = canvas.getContext("2d");

const toggleBtn = document.getElementById("toggleBtn");
const resetBtn = document.getElementById("resetBtn");
const randomPathBtn = document.getElementById("randomPathBtn");

const measRange = document.getElementById("measRange");
const procRange = document.getElementById("procRange");
const measValue = document.getElementById("measValue");
const procValue = document.getElementById("procValue");

const statusStat = document.getElementById("statusStat");
const frameStat = document.getElementById("frameStat");
const rawErrStat = document.getElementById("rawErrStat");
const kalErrStat = document.getElementById("kalErrStat");

const state = {
  running: false,
  timer: null,
  t: 0,
  dt: 1,
  measurementNoise: Number(measRange.value),
  processNoise: Number(procRange.value),
  truePos: { x: 180, y: 280 },
  trueVel: { x: 3.2, y: 1.6 },
  truePath: [],
  measPath: [],
  estPath: [],
  rawErrSq: 0,
  kalErrSq: 0,
  samples: 0,
  kalman: null
};

function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function createKalman(initialX, initialY) {
  return {
    x: [[initialX], [initialY], [0], [0]],
    P: [
      [400, 0, 0, 0],
      [0, 400, 0, 0],
      [0, 0, 120, 0],
      [0, 0, 0, 120]
    ]
  };
}

function matMul(A, B) {
  const r = A.length;
  const c = B[0].length;
  const n = B.length;
  const out = Array.from({ length: r }, () => Array(c).fill(0));
  for (let i = 0; i < r; i += 1) {
    for (let k = 0; k < n; k += 1) {
      for (let j = 0; j < c; j += 1) {
        out[i][j] += A[i][k] * B[k][j];
      }
    }
  }
  return out;
}

function matAdd(A, B) {
  return A.map((row, i) => row.map((v, j) => v + B[i][j]));
}

function matSub(A, B) {
  return A.map((row, i) => row.map((v, j) => v - B[i][j]));
}

function matTranspose(A) {
  const out = Array.from({ length: A[0].length }, () => Array(A.length).fill(0));
  for (let i = 0; i < A.length; i += 1) {
    for (let j = 0; j < A[0].length; j += 1) {
      out[j][i] = A[i][j];
    }
  }
  return out;
}

function matInv2(M) {
  const a = M[0][0];
  const b = M[0][1];
  const c = M[1][0];
  const d = M[1][1];
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-9) {
    return [[1, 0], [0, 1]];
  }
  const invDet = 1 / det;
  return [
    [d * invDet, -b * invDet],
    [-c * invDet, a * invDet]
  ];
}

function stepKalman(measuredX, measuredY) {
  const dt = state.dt;
  const q = state.processNoise;
  const r = state.measurementNoise;

  const F = [
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
  ];

  const H = [
    [1, 0, 0, 0],
    [0, 1, 0, 0]
  ];

  const Q = [
    [q, 0, 0, 0],
    [0, q, 0, 0],
    [0, 0, q * 0.45, 0],
    [0, 0, 0, q * 0.45]
  ];

  const R = [
    [r * r, 0],
    [0, r * r]
  ];

  const I = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
  ];

  const k = state.kalman;

  // Predict
  k.x = matMul(F, k.x);
  k.P = matAdd(matMul(matMul(F, k.P), matTranspose(F)), Q);

  // Update
  const z = [[measuredX], [measuredY]];
  const y = matSub(z, matMul(H, k.x));
  const S = matAdd(matMul(matMul(H, k.P), matTranspose(H)), R);
  const K = matMul(matMul(k.P, matTranspose(H)), matInv2(S));

  k.x = matAdd(k.x, matMul(K, y));
  k.P = matMul(matSub(I, matMul(K, H)), k.P);

  return {
    x: k.x[0][0],
    y: k.x[1][0]
  };
}

function clampBounds() {
  if (state.truePos.x < 40 || state.truePos.x > canvas.width - 40) {
    state.trueVel.x *= -1;
  }
  if (state.truePos.y < 40 || state.truePos.y > canvas.height - 40) {
    state.trueVel.y *= -1;
  }
}

function pushHistory(list, point, max = 280) {
  list.push(point);
  if (list.length > max) list.shift();
}

function advanceSimulation() {
  state.t += state.dt;

  const wobbleX = Math.sin(state.t * 0.045) * 0.28;
  const wobbleY = Math.cos(state.t * 0.033) * 0.22;

  state.trueVel.x += wobbleX * 0.05;
  state.trueVel.y += wobbleY * 0.05;

  state.truePos.x += state.trueVel.x;
  state.truePos.y += state.trueVel.y;
  clampBounds();

  const measuredX = state.truePos.x + randn() * state.measurementNoise;
  const measuredY = state.truePos.y + randn() * state.measurementNoise;

  const estimate = stepKalman(measuredX, measuredY);

  pushHistory(state.truePath, { x: state.truePos.x, y: state.truePos.y });
  pushHistory(state.measPath, { x: measuredX, y: measuredY });
  pushHistory(state.estPath, estimate);

  const rawE = Math.hypot(measuredX - state.truePos.x, measuredY - state.truePos.y);
  const kalE = Math.hypot(estimate.x - state.truePos.x, estimate.y - state.truePos.y);

  state.rawErrSq += rawE * rawE;
  state.kalErrSq += kalE * kalE;
  state.samples += 1;

  render();
}

function drawBackground() {
  ctx.fillStyle = "#11170b";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = "rgba(143, 176, 101, 0.12)";
  for (let x = 0; x <= canvas.width; x += 42) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
  }
  for (let y = 0; y <= canvas.height; y += 42) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }
}

function drawTrail(points, color, width) {
  if (points.length < 2) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i += 1) {
    ctx.lineTo(points[i].x, points[i].y);
  }
  ctx.stroke();
}

function drawPoints() {
  const t = state.truePath[state.truePath.length - 1];
  const m = state.measPath[state.measPath.length - 1];
  const e = state.estPath[state.estPath.length - 1];

  if (t) {
    ctx.beginPath();
    ctx.arc(t.x, t.y, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
  }

  if (m) {
    ctx.beginPath();
    ctx.arc(m.x, m.y, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#ffd46a";
    ctx.fill();
  }

  if (e) {
    ctx.beginPath();
    ctx.arc(e.x, e.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#74d4ff";
    ctx.fill();
  }
}

function updatePanel() {
  measValue.textContent = String(state.measurementNoise);
  procValue.textContent = state.processNoise.toFixed(2);

  statusStat.textContent = state.running ? "running" : "idle";
  frameStat.textContent = String(state.samples);

  const rawRmse = state.samples ? Math.sqrt(state.rawErrSq / state.samples) : 0;
  const kalRmse = state.samples ? Math.sqrt(state.kalErrSq / state.samples) : 0;

  rawErrStat.textContent = rawRmse.toFixed(2);
  kalErrStat.textContent = kalRmse.toFixed(2);
}

function render() {
  drawBackground();
  drawTrail(state.truePath, "rgba(255,255,255,0.92)", 2.2);
  drawTrail(state.measPath, "rgba(255,212,106,0.55)", 1.5);
  drawTrail(state.estPath, "rgba(116,212,255,0.9)", 2.2);
  drawPoints();
  updatePanel();
}

function randomizeTrajectory() {
  state.truePos = {
    x: 100 + Math.random() * (canvas.width - 200),
    y: 100 + Math.random() * (canvas.height - 200)
  };
  state.trueVel = {
    x: (Math.random() * 2 + 2) * (Math.random() < 0.5 ? -1 : 1),
    y: (Math.random() * 2 + 1.5) * (Math.random() < 0.5 ? -1 : 1)
  };
}

function resetSimulation(keepPath = false) {
  if (!keepPath) randomizeTrajectory();
  state.t = 0;
  state.truePath = [];
  state.measPath = [];
  state.estPath = [];
  state.rawErrSq = 0;
  state.kalErrSq = 0;
  state.samples = 0;
  state.kalman = createKalman(state.truePos.x, state.truePos.y);
  render();
}

toggleBtn.addEventListener("click", () => {
  state.running = !state.running;
  toggleBtn.textContent = state.running ? "Pause" : "Start";

  if (state.running) {
    state.timer = setInterval(advanceSimulation, 34);
  } else if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }

  updatePanel();
});

resetBtn.addEventListener("click", () => {
  resetSimulation(false);
});

randomPathBtn.addEventListener("click", () => {
  randomizeTrajectory();
  resetSimulation(true);
});

measRange.addEventListener("input", () => {
  state.measurementNoise = Number(measRange.value);
  updatePanel();
});

procRange.addEventListener("input", () => {
  state.processNoise = Number(procRange.value);
  updatePanel();
});

resetSimulation(false);
