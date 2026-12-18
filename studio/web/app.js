import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const viewportEl = document.getElementById("viewport-3d");
const wsStatusEl = document.getElementById("ws-status");
const reflexStatusEl = document.getElementById("reflex-status");
const timeReadoutEl = document.getElementById("time-readout");
const cameraFeedEl = document.getElementById("camera-feed");
const emotionLabelEl = document.getElementById("emotion-label");
const faceCanvas = document.getElementById("face-canvas");
const faceCtx = faceCanvas.getContext("2d");
const tofBarsEl = document.getElementById("tof-bars");
const jointsReadoutEl = document.getElementById("joints-readout");

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f141c);

const camera = new THREE.PerspectiveCamera(48, 1.4, 0.01, 20);
camera.position.set(-0.55, 1.18, 0.65);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
viewportEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.74, 0);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.65));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.1);
dirLight.position.set(0.8, 2.2, 1.1);
scene.add(dirLight);

const floorMesh = new THREE.Mesh(
  new THREE.PlaneGeometry(4, 4),
  new THREE.MeshStandardMaterial({ color: 0x1a2230, roughness: 0.9 })
);
floorMesh.rotation.x = -Math.PI / 2;
scene.add(floorMesh);

// MuJoCo frame (X fwd, Y left, Z up) mapped cleanly via -90 deg X rotation.
const mujocoRoot = new THREE.Group();
mujocoRoot.rotation.x = -Math.PI / 2;
scene.add(mujocoRoot);

let sceneInitialized = false;
let deskGroup = new THREE.Group();
let robotGroup = new THREE.Group();
let neckPanGroup = new THREE.Group();
let neckTiltGroup = new THREE.Group();
let armShoulderGroup = new THREE.Group();
let armElbowGroup = new THREE.Group();
let goalMesh = null;
const objectMeshes = new Map();
const wheelMeshes = [];
const tofDots = [];

let latestPayload = null;
let socket = null;

function rgbaToColor(rgba) {
  return new THREE.Color(rgba[0], rgba[1], rgba[2]);
}

function buildSceneFromPayload(payload) {
  mujocoRoot.clear();
  objectMeshes.clear();
  wheelMeshes.length = 0;
  tofDots.length = 0;

  const d = payload.desk;
  deskGroup = new THREE.Group();
  const topMat = new THREE.MeshStandardMaterial({
    color: rgbaToColor(d.rgba),
    roughness: 0.65,
  });
  const deskTop = new THREE.Mesh(
    new THREE.BoxGeometry(d.length_x_m, d.width_y_m, d.thickness_m),
    topMat
  );
  deskTop.position.set(0, 0, d.height_m - 0.5 * d.thickness_m);
  deskGroup.add(deskTop);

  const edgeGeo = new THREE.EdgesGeometry(
    new THREE.BoxGeometry(d.length_x_m + 0.002, d.width_y_m + 0.002, d.thickness_m + 0.002)
  );
  const edgeLine = new THREE.LineSegments(
    edgeGeo,
    new THREE.LineBasicMaterial({ color: 0xef4444 })
  );
  edgeLine.position.copy(deskTop.position);
  deskGroup.add(edgeLine);
  mujocoRoot.add(deskGroup);

  if (payload.goal_zone) {
    const gz = payload.goal_zone;
    goalMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(gz.radius_m, gz.radius_m, 0.002, 28),
      new THREE.MeshBasicMaterial({
        color: rgbaToColor(gz.rgba),
        transparent: true,
        opacity: 0.72,
      })
    );
    goalMesh.rotation.x = Math.PI / 2;
    goalMesh.position.set(gz.pos_xy[0], gz.pos_xy[1], d.height_m + 0.0015);
    mujocoRoot.add(goalMesh);
  }

  for (const [objId, obj] of Object.entries(payload.objects || {})) {
    const mat = new THREE.MeshStandardMaterial({ color: rgbaToColor(obj.rgba) });
    let geo;
    if (obj.kind === "mug") {
      geo = new THREE.CylinderGeometry(0.018, 0.018, 0.07, 20);
    } else if (obj.kind === "pen") {
      geo = new THREE.CylinderGeometry(0.005, 0.005, 0.12, 12);
    } else if (obj.kind === "sticky_note") {
      geo = new THREE.BoxGeometry(0.038, 0.038, 0.006);
    } else {
      geo = new THREE.BoxGeometry(0.04, 0.04, 0.04);
    }
    const mesh = new THREE.Mesh(geo, mat);
    if (obj.kind === "mug") {
      mesh.rotation.x = Math.PI / 2;
    }
    mujocoRoot.add(mesh);
    objectMeshes.set(objId, mesh);
  }

  const s = payload.spec;
  const b = s.body;
  const chassisH = 0.60 * b.height_m;
  const zBottom = -0.5 * b.height_m;
  const chassisCenterZ = zBottom + 0.002 * s.scale + 0.5 * chassisH;
  const chassisTopZ = zBottom + 0.002 * s.scale + chassisH;

  robotGroup = new THREE.Group();
  const chassis = new THREE.Mesh(
    new THREE.BoxGeometry(b.length_m, b.width_m, chassisH),
    new THREE.MeshStandardMaterial({ color: 0xe5e7eb, roughness: 0.4 })
  );
  chassis.position.set(0, 0, chassisCenterZ);
  robotGroup.add(chassis);

  const wr = 0.5 * s.wheel_diameter_m;
  const ww = 0.010 * s.scale;
  const wx = 0.35 * b.length_m;
  const wy = 0.5 * b.width_m + 0.5 * ww + 0.001 * s.scale;
  const wz = zBottom + wr - 0.012 * s.scale;
  const wheelGeo = new THREE.CylinderGeometry(wr, wr, ww, 20);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1f2937 });
  for (const [px, py] of [
    [wx, wy],
    [wx, -wy],
    [-wx, wy],
    [-wx, -wy],
  ]) {
    const wMesh = new THREE.Mesh(wheelGeo, wheelMat);
    wMesh.position.set(px, py, wz);
    robotGroup.add(wMesh);
    wheelMeshes.push(wMesh);
  }

  for (const coord of s.tof_positions_m) {
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.0035 * s.scale, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0x22c55e })
    );
    dot.position.set(coord[0], coord[1], coord[2]);
    robotGroup.add(dot);
    tofDots.push(dot);
  }

  neckPanGroup = new THREE.Group();
  neckPanGroup.position.set(0.10 * b.length_m, 0, chassisTopZ);
  neckTiltGroup = new THREE.Group();
  neckTiltGroup.position.set(0, 0, 0.010 * s.scale);

  const headLx = 0.48 * b.length_m;
  const headLy = 0.65 * b.width_m;
  const headLz = 0.25 * b.height_m;
  const headMesh = new THREE.Mesh(
    new THREE.BoxGeometry(headLx, headLy, headLz),
    new THREE.MeshStandardMaterial({ color: 0x334155 })
  );
  headMesh.position.set(0, 0, 0.5 * headLz);
  const screenMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.002, 0.76 * headLy, 0.56 * headLz),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
  );
  screenMesh.position.set(0.5 * headLx + 0.001, 0, 0.45 * headLz);
  neckTiltGroup.add(headMesh, screenMesh);
  neckPanGroup.add(neckTiltGroup);
  robotGroup.add(neckPanGroup);

  armShoulderGroup = new THREE.Group();
  armShoulderGroup.position.set(0, -(0.5 * b.width_m + 0.006 * s.scale), chassisCenterZ + 0.18 * chassisH);
  const upperLen = 0.25 * b.height_m;
  const upperMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.004 * s.scale, 0.004 * s.scale, upperLen, 10),
    new THREE.MeshStandardMaterial({ color: 0xcbd5e1 })
  );
  upperMesh.rotation.x = Math.PI / 2;
  upperMesh.position.set(0, 0, 0.5 * upperLen);
  armShoulderGroup.add(upperMesh);

  armElbowGroup = new THREE.Group();
  armElbowGroup.position.set(0, 0, upperLen);
  const foreLen = 0.22 * b.height_m;
  const foreMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.0034 * s.scale, 0.0034 * s.scale, foreLen, 10),
    new THREE.MeshStandardMaterial({ color: 0xf97316 })
  );
  foreMesh.rotation.z = Math.PI / 2;
  foreMesh.position.set(0.5 * foreLen, 0, 0);
  armElbowGroup.add(foreMesh);
  armShoulderGroup.add(armElbowGroup);
  robotGroup.add(armShoulderGroup);

  mujocoRoot.add(robotGroup);
  sceneInitialized = true;
}

function updateSceneFromPayload(payload) {
  if (!sceneInitialized) {
    buildSceneFromPayload(payload);
  }
  const rp = payload.robot_pose;
  robotGroup.position.set(rp.pos_xyz[0], rp.pos_xyz[1], rp.pos_xyz[2]);
  robotGroup.quaternion.set(
    rp.quat_wxyz[1],
    rp.quat_wxyz[2],
    rp.quat_wxyz[3],
    rp.quat_wxyz[0]
  );

  const j = payload.joints;
  neckPanGroup.rotation.z = THREE.MathUtils.degToRad(j.neck_pan_deg);
  neckTiltGroup.rotation.y = THREE.MathUtils.degToRad(j.neck_tilt_deg);
  armShoulderGroup.rotation.y = THREE.MathUtils.degToRad(j.arm_shoulder_deg);
  armElbowGroup.rotation.y = THREE.MathUtils.degToRad(j.arm_elbow_deg);

  for (const [objId, obj] of Object.entries(payload.objects || {})) {
    const mesh = objectMeshes.get(objId);
    if (mesh) {
      mesh.position.set(obj.pos_xyz[0], obj.pos_xyz[1], obj.pos_xyz[2]);
    }
  }

  const thr = payload.edge_threshold_m;
  payload.edge_distances_m.forEach((dist, idx) => {
    if (tofDots[idx]) {
      tofDots[idx].material.color.setHex(dist > thr ? 0xef4444 : 0x22c55e);
    }
  });
}

function updateHud(payload) {
  timeReadoutEl.textContent = `t = ${payload.timestamp_s.toFixed(2)} s`;
  emotionLabelEl.textContent = payload.emotion;

  if (payload.camera_png_b64) {
    cameraFeedEl.src = `data:image/png;base64,${payload.camera_png_b64}`;
  }

  if (payload.estop_active) {
    reflexStatusEl.textContent = "E-STOP LATCHED";
    reflexStatusEl.className = "pill pill-danger";
  } else if (payload.reflex_active) {
    reflexStatusEl.textContent = `Reflex Active (${payload.reflex_trigger_count})`;
    reflexStatusEl.className = "pill pill-danger";
  } else {
    reflexStatusEl.textContent = `Safety: OK (${payload.reflex_trigger_count})`;
    reflexStatusEl.className = "pill pill-ok";
  }

  const labels = ["FL", "FR", "RL", "RR"];
  const thr = payload.edge_threshold_m;
  tofBarsEl.innerHTML = payload.edge_distances_m
    .map((dist, idx) => {
      const pct = Math.min(100, Math.round((dist / 0.20) * 100));
      const danger = dist > thr ? "danger" : "";
      return `<div class="tof-row">
        <span class="mono">${labels[idx]}</span>
        <div class="tof-track"><div class="tof-fill ${danger}" style="width:${pct}%"></div></div>
        <span class="mono">${(dist * 100).toFixed(1)} cm</span>
      </div>`;
    })
    .join("");

  const j = payload.joints;
  jointsReadoutEl.textContent =
    `pan=${j.neck_pan_deg.toFixed(1)}° tilt=${j.neck_tilt_deg.toFixed(1)}° | ` +
    `wL=${j.wheel_left_rad_s.toFixed(1)} wR=${j.wheel_right_rad_s.toFixed(1)} rad/s`;
}

function drawVirtualFace(nowMs) {
  const w = faceCanvas.width;
  const h = faceCanvas.height;
  faceCtx.fillStyle = "#080c12";
  faceCtx.fillRect(0, 0, w, h);

  const payload = latestPayload;
  const isAlert = payload && (payload.estop_active || payload.reflex_active || payload.emotion === "alert");
  const emotion = isAlert ? "alert" : payload ? payload.emotion : "neutral";
  const blink = !isAlert && nowMs % 3600 < 140;

  const eyeColor =
    emotion === "alert"
      ? "#ef4444"
      : emotion === "happy"
      ? "#4ade80"
      : emotion === "thinking"
      ? "#facc15"
      : "#38bdf8";

  faceCtx.fillStyle = eyeColor;
  faceCtx.strokeStyle = eyeColor;
  faceCtx.lineWidth = 5;

  const eyeCenters = [w * 0.34, w * 0.66];
  const cy = h * 0.48;
  for (const cx of eyeCenters) {
    if (blink || emotion === "sleepy") {
      faceCtx.beginPath();
      faceCtx.moveTo(cx - 24, cy + 4);
      faceCtx.lineTo(cx + 24, cy + 4);
      faceCtx.stroke();
    } else if (emotion === "happy") {
      faceCtx.beginPath();
      faceCtx.arc(cx, cy + 10, 22, Math.PI * 1.15, Math.PI * 1.85);
      faceCtx.stroke();
    } else if (emotion === "alert") {
      faceCtx.beginPath();
      faceCtx.arc(cx, cy, 18, 0, Math.PI * 2);
      faceCtx.fill();
    } else {
      const rx = emotion === "listening" ? 20 : 16;
      const ry = emotion === "thinking" ? 13 : 22;
      faceCtx.beginPath();
      faceCtx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      faceCtx.fill();
    }
  }
}

function sendCommand(cmd) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(cmd));
  }
}

async function connectWebSocket() {
  let wsPort = new URLSearchParams(window.location.search).get("ws_port") || "8765";
  try {
    const resp = await fetch("./config.json");
    if (resp.ok) {
      const cfg = await resp.json();
      if (cfg.ws_port) wsPort = String(cfg.ws_port);
    }
  } catch {
    // Fallback to default port 8765
  }

  const wsUrl = `ws://${window.location.hostname || "127.0.0.1"}:${wsPort}`;
  socket = new WebSocket(wsUrl);
  socket.onopen = () => {
    wsStatusEl.textContent = "WS: Connected";
    wsStatusEl.className = "pill pill-ok";
  };
  socket.onclose = () => {
    wsStatusEl.textContent = "WS: Disconnected";
    wsStatusEl.className = "pill pill-warn";
    setTimeout(connectWebSocket, 1500);
  };
  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === "error") return;
    latestPayload = data;
    updateSceneFromPayload(data);
    updateHud(data);
  };
}

document.querySelectorAll("[data-emotion]").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendCommand({ type: "set_emotion", emotion: btn.dataset.emotion });
  });
});

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const parts = btn.dataset.action.split(",").map(Number);
    sendCommand({ type: "teleop", action: parts });
  });
});

document.getElementById("btn-estop").addEventListener("click", () => {
  sendCommand({ type: "estop" });
});

document.getElementById("btn-reset").addEventListener("click", () => {
  sendCommand({ type: "reset", seed: 42 });
});

window.addEventListener("keydown", (event) => {
  const key = event.key.toLowerCase();
  if (key === "w") sendCommand({ type: "teleop", action: [0.6, 0.6, 0, 0] });
  else if (key === "s") sendCommand({ type: "teleop", action: [-0.6, -0.6, 0, 0] });
  else if (key === "a") sendCommand({ type: "teleop", action: [-0.5, 0.5, 0, 0] });
  else if (key === "d") sendCommand({ type: "teleop", action: [0.5, -0.5, 0, 0] });
  else if (event.key === "ArrowLeft") sendCommand({ type: "teleop", action: [0, 0, 0.4, 0] });
  else if (event.key === "ArrowRight") sendCommand({ type: "teleop", action: [0, 0, -0.4, 0] });
  else if (event.key === "ArrowUp") sendCommand({ type: "teleop", action: [0, 0, 0, 0.4] });
  else if (event.key === "ArrowDown") sendCommand({ type: "teleop", action: [0, 0, 0, -0.4] });
  else if (event.code === "Space") {
    event.preventDefault();
    sendCommand({ type: "estop" });
  } else if (key === "r") {
    sendCommand({ type: "reset", seed: 42 });
  }
});

function resizeRenderer() {
  const w = viewportEl.clientWidth || 640;
  const h = viewportEl.clientHeight || 480;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

window.addEventListener("resize", resizeRenderer);
resizeRenderer();
connectWebSocket();

function animate(nowMs) {
  requestAnimationFrame(animate);
  controls.update();
  drawVirtualFace(nowMs);
  renderer.render(scene, camera);
}

requestAnimationFrame(animate);
