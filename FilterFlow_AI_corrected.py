import os
import base64
import threading
from collections import deque, Counter

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template_string, request, jsonify

# =========================================================
# Flask + MediaPipe setup
# Keep hand_landmarker.task in the same folder as app.py
# =========================================================
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Missing model file: {MODEL_PATH}\n"
        "Place hand_landmarker.task in the same folder as app.py."
    )

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

landmarker_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.55,
    min_hand_presence_confidence=0.55,
)

landmarker = HandLandmarker.create_from_options(landmarker_options)
detector_lock = threading.Lock()
count_history = deque(maxlen=5)

FILTER_NAMES = {
    0: "Normal",
    1: "Black & White",
    2: "Vintage",
    3: "Cool Tone",
    4: "Sepia",
    5: "Neon Edge",
}


# =========================================================
# Finger counting helpers
# =========================================================
def joint_angle(a, b, c):
    """Calculate the angle ABC in degrees using 3D landmarks."""
    a = np.array([a.x, a.y, a.z], dtype=np.float32)
    b = np.array([b.x, b.y, b.z], dtype=np.float32)
    c = np.array([c.x, c.y, c.z], dtype=np.float32)

    ba = a - b
    bc = c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-6:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def point_distance(a, b):
    """Distance between two normalized landmarks."""
    aa = np.array([a.x, a.y, a.z], dtype=np.float32)
    bb = np.array([b.x, b.y, b.z], dtype=np.float32)
    return float(np.linalg.norm(aa - bb))


def count_fingers(hand):
    """
    Estimate the number of extended fingers (0-5) from MediaPipe landmarks.
    Angle-based checks avoid relying only on image x/y direction, which can
    change when the hand is rotated. Recognition is still an estimate.
    """
    count = 0

    # Non-thumb fingers: MCP, PIP, DIP, TIP.
    finger_groups = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]

    for mcp, pip, dip, tip in finger_groups:
        pip_angle = joint_angle(hand[mcp], hand[pip], hand[tip])
        dip_angle = joint_angle(hand[pip], hand[dip], hand[tip])
        # A straight finger has a relatively open PIP and DIP joint.
        if pip_angle >= 150 and dip_angle >= 140:
            count += 1

    # Thumb: require both a straight thumb joint and meaningful separation
    # from the index knuckle. The additive distance margin is less sensitive
    # to small landmark jitter than a ratio alone.
    thumb_angle = joint_angle(hand[2], hand[3], hand[4])
    tip_to_index = point_distance(hand[4], hand[5])
    ip_to_index = point_distance(hand[3], hand[5])
    if thumb_angle >= 145 and tip_to_index > ip_to_index + 0.025:
        count += 1

    return max(0, min(5, count))


# =========================================================
# Image filters
# =========================================================
def apply_filter(image, finger_count):
    """Apply the selected filter and return a BGR image."""
    if finger_count == 0:
        return image

    if finger_count == 1:  # Black & White
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if finger_count == 2:  # Vintage
        img = image.astype(np.float32)
        blue, green, red = cv2.split(img)
        vintage = cv2.merge((
            np.clip(blue * 0.9 + 20, 0, 255),
            np.clip(green * 0.95 + 10, 0, 255),
            np.clip(red * 1.05, 0, 255),
        )).astype(np.uint8)
        return cv2.convertScaleAbs(vintage, alpha=0.9, beta=8)

    if finger_count == 3:  # Cool Tone
        img = image.astype(np.float32)
        b, g, r = cv2.split(img)
        return cv2.merge((
            np.clip(b * 1.12 + 8, 0, 255),
            np.clip(g * 1.02, 0, 255),
            np.clip(r * 0.88, 0, 255),
        )).astype(np.uint8)

    if finger_count == 4:  # Sepia
        sepia_kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ], dtype=np.float32)
        sepia = cv2.transform(image, sepia_kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)

    if finger_count == 5:  # Neon Edge
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 150)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        neon = np.zeros_like(image)
        neon[:, :, 0] = edges
        neon[:, :, 1] = np.clip(edges.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
        return cv2.addWeighted(image, 0.18, neon, 1.0, 0)

    return image


def encode_jpeg(image):
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
    )
    if not ok:
        raise ValueError("Could not encode processed camera frame.")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


# =========================================================
# Responsive web interface
# =========================================================
PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FilterFlow AI | Gesture Filters</title>
<style>
:root {
  color-scheme: dark;
  --bg: #0b1020;
  --panel: #141b2f;
  --panel2: #1b2540;
  --text: #f3f6ff;
  --muted: #a8b3cc;
  --accent: #78f0c4;
  --accent2: #8ba5ff;
  --danger: #ff6f83;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  background: radial-gradient(circle at top left, #202e51 0, var(--bg) 48%);
  color: var(--text);
  font-family: Inter, Segoe UI, Arial, sans-serif;
}
main { width: min(1120px, 94vw); margin: 0 auto; padding: 26px 0 36px; }
header { display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 22px; }
.brand { font-weight: 800; font-size: clamp(1.25rem, 3vw, 1.8rem); letter-spacing: -.04em; }
.brand span { color: var(--accent); }
.pill { border: 1px solid #33415f; background: #111a2d; padding: 8px 12px; border-radius: 999px; color: var(--muted); font-size: .85rem; }
.intro { margin-bottom: 22px; }
h1 { margin: 0 0 8px; font-size: clamp(1.7rem, 4vw, 2.6rem); letter-spacing: -.04em; }
.intro p { margin: 0; color: var(--muted); line-height: 1.55; }
.layout { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(260px, .85fr); gap: 18px; align-items: start; }
.card { background: rgba(20,27,47,.94); border: 1px solid #293653; border-radius: 22px; padding: 16px; box-shadow: 0 18px 50px #0002; min-width: 0; }
.camera-wrap { background: #070b14; border-radius: 15px; overflow: hidden; position: relative; aspect-ratio: 4 / 3; display: grid; place-items: center; }
video, #processed { display: block; width: 100%; height: 100%; object-fit: contain; }
#processed { display: none; }
.overlay { position: absolute; left: 12px; top: 12px; padding: 7px 10px; border-radius: 999px; background: #050912c9; font-size: .8rem; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
button { border: 0; border-radius: 12px; padding: 11px 15px; font-size: .95rem; font-weight: 750; cursor: pointer; transition: transform .12s, opacity .12s; }
button:hover { transform: translateY(-1px); }
button:disabled { opacity: .45; cursor: not-allowed; transform: none; }
.primary { background: var(--accent); color: #092016; }
.secondary { background: #293653; color: var(--text); }
.capture { background: var(--accent2); color: #10182d; }
.status { min-height: 24px; margin: 12px 0 0; color: var(--muted); font-size: .9rem; line-height: 1.4; }
.status.error { color: var(--danger); }
.side-title { font-size: 1.05rem; font-weight: 800; margin: 2px 0 12px; }
.current { background: linear-gradient(135deg, #203852, #202947); border: 1px solid #3a5070; border-radius: 16px; padding: 16px; margin-bottom: 16px; }
.current small { color: var(--muted); display: block; margin-bottom: 7px; }
.current strong { display: block; font-size: 1.45rem; }
.current .count { color: var(--accent); font-size: .9rem; margin-top: 8px; }
.filter-list { display: grid; gap: 9px; }
.filter-item { display: flex; align-items: center; gap: 10px; background: #10182a; border: 1px solid #283653; border-radius: 12px; padding: 10px 12px; }
.filter-item.active { border-color: var(--accent); background: #18342f; }
.number { width: 28px; height: 28px; flex: 0 0 28px; border-radius: 9px; display: grid; place-items: center; background: #293653; font-weight: 800; }
.filter-item.active .number { background: var(--accent); color: #092016; }
.filter-item span:last-child { font-size: .92rem; }
.tips { color: var(--muted); font-size: .88rem; line-height: 1.55; margin: 15px 0 0; }
@media (max-width: 780px) {
  main { width: min(100% - 22px, 600px); padding-top: 16px; }
  header { align-items: flex-start; flex-direction: column; }
  .layout { grid-template-columns: 1fr; }
  .card { padding: 12px; border-radius: 18px; }
  .camera-wrap { aspect-ratio: 3 / 4; }
  .controls button { flex: 1 1 120px; }
}
</style>
</head>
<body>
<main>
  <header>
    <div class="brand">FilterFlow <span>AI</span></div>
    <div class="pill">Hand Gesture Photo Filters</div>
  </header>
  <section class="intro">
    <h1>Control filters with your hand.</h1>
    <p>Show 0–5 fingers to change the camera effect. Allow camera access when your browser asks.</p>
  </section>
  <section class="layout">
    <div class="card">
      <div class="camera-wrap">
        <video id="video" autoplay playsinline muted></video>
        <img id="processed" alt="Camera preview with selected filter">
        <div class="overlay" id="cameraBadge">Camera stopped</div>
      </div>
      <div class="controls">
        <button class="primary" id="startBtn">Start camera</button>
        <button class="secondary" id="stopBtn" disabled>Stop camera</button>
        <button class="capture" id="captureBtn" disabled>Capture photo</button>
      </div>
      <p class="status" id="status">Press Start camera to begin.</p>
      <canvas id="canvas" hidden></canvas>
      <a id="downloadLink" hidden download="filterflow-capture.jpg">Download captured photo</a>
    </div>
    <aside class="card">
      <div class="side-title">Active filter</div>
      <div class="current">
        <small>Detected gesture</small>
        <strong id="activeFilter">Normal</strong>
        <div class="count" id="fingerCount">0 fingers detected</div>
      </div>
      <div class="side-title">Gesture guide</div>
      <div class="filter-list" id="filterList">
        <div class="filter-item active" data-count="0"><span class="number">0</span><span>Normal</span></div>
        <div class="filter-item" data-count="1"><span class="number">1</span><span>Black &amp; White</span></div>
        <div class="filter-item" data-count="2"><span class="number">2</span><span>Vintage</span></div>
        <div class="filter-item" data-count="3"><span class="number">3</span><span>Cool Tone</span></div>
        <div class="filter-item" data-count="4"><span class="number">4</span><span>Sepia</span></div>
        <div class="filter-item" data-count="5"><span class="number">5</span><span>Neon Edge</span></div>
      </div>
      <p class="tips">Tip: Keep your full hand visible, palm facing the camera, fingers separated, and use steady lighting. Finger recognition is an estimate and may vary with hand position.</p>
    </aside>
  </section>
</main>
<script>
const video = document.getElementById('video');
const processed = document.getElementById('processed');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const captureBtn = document.getElementById('captureBtn');
const statusEl = document.getElementById('status');
const badge = document.getElementById('cameraBadge');
const activeFilter = document.getElementById('activeFilter');
const fingerCountEl = document.getElementById('fingerCount');
const downloadLink = document.getElementById('downloadLink');

let stream = null;
let timerId = null;
let requestInProgress = false;
let latestImageUrl = null;
let lastSentAt = 0;
const filterNames = ['Normal', 'Black & White', 'Vintage', 'Cool Tone', 'Sepia', 'Neon Edge'];

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle('error', isError);
}
function updateFilter(count, name, handDetected = true) {
  if (!handDetected) {
    activeFilter.textContent = 'Normal';
    fingerCountEl.textContent = 'No Hand Detected';
    document.querySelectorAll('.filter-item').forEach(item => {
      item.classList.toggle('active', Number(item.dataset.count) === 0);
    });
    return;
  }
  activeFilter.textContent = name || filterNames[count] || 'Normal';
  fingerCountEl.textContent = `${count} finger${count === 1 ? '' : 's'} detected`;
  document.querySelectorAll('.filter-item').forEach(item => {
    item.classList.toggle('active', Number(item.dataset.count) === count);
  });
}
async function processFrame() {
  if (!stream || requestInProgress || video.readyState < 2) return;
  const now = Date.now();
  if (now - lastSentAt < 180) return;
  lastSentAt = now;
  requestInProgress = true;
  try {
    const maxWidth = 640;
    const scale = Math.min(1, maxWidth / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const image = canvas.toDataURL('image/jpeg', 0.78);
    const response = await fetch('/process', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image})
    });
    if (!response.ok) throw new Error(`Server error (${response.status})`);
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || 'Could not process frame');
    processed.src = `data:image/jpeg;base64,${data.image}`;
    processed.style.display = 'block';
    video.style.display = 'none';
    latestImageUrl = processed.src;
    updateFilter(data.count, data.filter, data.hand_detected);
    badge.textContent = data.hand_detected ? 'Hand detected' : 'No hand detected';
    setStatus(data.hand_detected
      ? 'Gesture tracking is running.'
      : 'Show your full hand in front of the camera.');
  } catch (error) {
    setStatus(error.message || 'Could not process camera frame.', true);
  } finally {
    requestInProgress = false;
  }
}
async function startCamera() {
  if (stream) return;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera access is not available. Open this site in a modern browser.');
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: 'user', width: {ideal: 640}, height: {ideal: 480}},
      audio: false
    });
    video.srcObject = stream;
    video.style.display = 'block';
    processed.style.display = 'none';
    await video.play();
    startBtn.disabled = true;
    stopBtn.disabled = false;
    captureBtn.disabled = false;
    badge.textContent = 'Camera starting…';
    setStatus('Camera started. Show your hand in front of the camera.');
    timerId = window.setInterval(processFrame, 200);
  } catch (error) {
    stream = null;
    setStatus(error.message || 'Camera could not start. Check browser camera permission.', true);
  }
}
function stopCamera() {
  if (timerId !== null) {
    clearInterval(timerId);
    timerId = null;
  }
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  }
  video.srcObject = null;
  video.style.display = 'block';
  processed.style.display = 'none';
  badge.textContent = 'Camera stopped';
  startBtn.disabled = false;
  stopBtn.disabled = true;
  captureBtn.disabled = true;
  setStatus('Camera stopped.');
}
function capturePhoto() {
  if (!latestImageUrl) {
    setStatus('Wait until a processed camera frame appears, then capture.', true);
    return;
  }
  downloadLink.href = latestImageUrl;
  downloadLink.hidden = false;
  downloadLink.textContent = 'Download captured photo';
  downloadLink.click();
  setStatus('Photo captured. If it did not download automatically, use the download link.');
}
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);
captureBtn.addEventListener('click', capturePhoto);
window.addEventListener('beforeunload', stopCamera);
</script>
</body>
</html>
"""


# =========================================================
# Flask routes
# =========================================================
@app.get("/")
def home():
    return render_template_string(PAGE)


@app.post("/process")
def process_frame():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")

    if not isinstance(data_url, str) or "," not in data_url:
        return jsonify(ok=False, error="No camera image was received."), 400

    try:
        encoded = data_url.split(",", 1)[1]
        raw = base64.b64decode(encoded, validate=True)
        array = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify(ok=False, error="The camera image could not be decoded."), 400

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with detector_lock:
            result = landmarker.detect(mp_image)

        hand_detected = bool(result.hand_landmarks)
        if hand_detected:
            detected = count_fingers(result.hand_landmarks[0])
            count_history.append(detected)

            # Majority vote across recent valid hand frames reduces flicker.
            counts = Counter(count_history)
            max_votes = max(counts.values())
            candidates = {value for value, votes in counts.items() if votes == max_votes}
            # If tied, prefer the most recent count among the tied candidates.
            finger_count = next(
                value for value in reversed(count_history) if value in candidates
            )
        else:
            # Don't mislabel an absent hand as a detected zero-finger gesture.
            count_history.clear()
            finger_count = 0  # fallback image filter only; UI says no hand

        output = apply_filter(frame, finger_count)
        if hand_detected:
            landmarks = result.hand_landmarks[0]
            height, width = output.shape[:2]
            for landmark in landmarks:
                px = int(landmark.x * width)
                py = int(landmark.y * height)
                if 0 <= px < width and 0 <= py < height:
                    cv2.circle(output, (px, py), 2, (120, 240, 196), -1)

        return jsonify(
            ok=True,
            count=finger_count,
            filter=FILTER_NAMES[finger_count],
            image=encode_jpeg(output),
            hand_detected=hand_detected,
        )
    except Exception as exc:
        app.logger.exception("Frame processing failed")
        return jsonify(ok=False, error=f"Frame processing failed: {exc}"), 500


if __name__ == "__main__":
    # Run from the project folder, then open http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
