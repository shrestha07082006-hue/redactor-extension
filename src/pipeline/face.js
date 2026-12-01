/**
 * BlazeFace ONNX Face Detection - Browser / WebGPU / WASM
 * Preprocesses image via OffscreenCanvas to planar NCHW [1, 3, 128, 128] RGB [0, 1]
 */
import * as Ort from "onnxruntime-web";

const FACE_MODEL_URL = "https://huggingface.co/garavv/blazeface-onnx/resolve/main/blaze.onnx";
const FACE_DEFAULT_MIN_CONF = 0.38;
const FACE_DEFAULT_IOU = 0.30;
const FACE_DEFAULT_MAX_DETECTIONS = 25;

let _faceSessionCache = null;
let _faceSessionPromise = null;

export function _iou(a, b) {
  const ax1 = Math.min(a[0], a[2]), ay1 = Math.min(a[1], a[3]);
  const ax2 = Math.max(a[0], a[2]), ay2 = Math.max(a[1], a[3]);
  const bx1 = Math.min(b[0], b[2]), by1 = Math.min(b[1], b[3]);
  const bx2 = Math.max(b[0], b[2]), by2 = Math.max(b[1], b[3]);
  const ix1 = Math.max(ax1, bx1), iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2), iy2 = Math.min(ay2, by2);
  const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (!inter) return 0;
  const ua = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const ub = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = ua + ub - inter;
  return union > 0 ? inter / union : 0;
}

export function _nmsFaceDetections(detections, iouThreshold = FACE_DEFAULT_IOU, maxDetections = FACE_DEFAULT_MAX_DETECTIONS) {
  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const det of sorted) {
    const isDuplicate = kept.some((k) => {
      if (_iou(k.bbox, det.bbox) > iouThreshold) return true;
      // Also suppress nested boxes (e.g. tile detection inside full-image detection)
      const ix1 = Math.max(Math.min(k.bbox[0], k.bbox[2]), Math.min(det.bbox[0], det.bbox[2]));
      const iy1 = Math.max(Math.min(k.bbox[1], k.bbox[3]), Math.min(det.bbox[1], det.bbox[3]));
      const ix2 = Math.min(Math.max(k.bbox[0], k.bbox[2]), Math.max(det.bbox[0], det.bbox[2]));
      const iy2 = Math.min(Math.max(k.bbox[1], k.bbox[3]), Math.max(det.bbox[1], det.bbox[3]));
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      if (!inter) return false;
      const areaK = Math.max(1, Math.abs(k.bbox[2] - k.bbox[0]) * Math.abs(k.bbox[3] - k.bbox[1]));
      const areaD = Math.max(1, Math.abs(det.bbox[2] - det.bbox[0]) * Math.abs(det.bbox[3] - det.bbox[1]));
      return inter / Math.min(areaK, areaD) > 0.5;
    });
    if (isDuplicate) continue;
    kept.push(det);
    if (kept.length >= maxDetections) break;
  }
  return kept;
}

export async function resolveFaceModelUrl() {
  if (typeof chrome !== "undefined" && chrome?.runtime?.getURL) {
    const local = chrome.runtime.getURL("models/blazeface/blaze.onnx");
    try {
      const head = await fetch(local, { method: "HEAD" });
      if (head.ok) return local;
    } catch {}
  }
  return FACE_MODEL_URL;
}

export async function loadFaceDetector(options = {}) {
  if (_faceSessionCache) return _faceSessionCache;
  if (_faceSessionPromise) return await _faceSessionPromise;

  _faceSessionPromise = (async () => {
    const t0 = performance.now();
    const modelUrl = await resolveFaceModelUrl();
    console.log(`[FACE] Loading BlazeFace model from: ${modelUrl}`);

    // Fast and stable on wasm/cpu; option to pass webgpu
    const executionProviders = options.useWebGpu ? ["webgpu", "wasm"] : ["wasm", "cpu"];
    if (Ort?.env) {
      Ort.env.logLevel = "error";
    }
    const session = await Ort.InferenceSession.create(modelUrl, {
      executionProviders,
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });

    _faceSessionCache = {
      session,
      modelUrl,
      backend: executionProviders[0] || "wasm",
      loadMs: performance.now() - t0,
    };
    console.log(`[FACE] BlazeFace detector loaded in ${_faceSessionCache.loadMs.toFixed(1)}ms (${_faceSessionCache.backend})`);
    return _faceSessionCache;
  })();

  try {
    return await _faceSessionPromise;
  } finally {
    _faceSessionPromise = null;
  }
}

/**
 * Runs a single BlazeFace pass on a region [sx, sy, sw, sh] of imageBitmapOrCanvas,
 * letterboxed aspect-preserving into 128x128 so faces on wide/tall ID cards & screenshots
 * are never distorted.
 */
async function _detectRegion(detector, imageBitmapOrCanvas, sx, sy, sw, sh, W, H, opts) {
  const { minConfidence, iouThreshold, maxDetections, redactionStyle, filter } = opts;
  const canvas = new OffscreenCanvas(128, 128);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, 128, 128);

  const scale = Math.min(128 / sw, 128 / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  const dx = (128 - dw) / 2;
  const dy = (128 - dh) / 2;

  if (filter) ctx.filter = filter;
  ctx.drawImage(imageBitmapOrCanvas, sx, sy, sw, sh, dx, dy, dw, dh);
  ctx.filter = "none";

  const imgData = ctx.getImageData(0, 0, 128, 128).data;
  const input = new Float32Array(1 * 3 * 128 * 128);
  for (let y = 0; y < 128; y++) {
    for (let x = 0; x < 128; x++) {
      const idx = (y * 128 + x) * 4;
      input[0 * 128 * 128 + y * 128 + x] = imgData[idx] / 255.0;
      input[1 * 128 * 128 + y * 128 + x] = imgData[idx + 1] / 255.0;
      input[2 * 128 * 128 + y * 128 + x] = imgData[idx + 2] / 255.0;
    }
  }

  const feeds = {
    image: new Ort.Tensor("float32", input, [1, 3, 128, 128]),
    conf_threshold: new Ort.Tensor("float32", new Float32Array([minConfidence]), [1]),
    max_detections: new Ort.Tensor("int64", BigInt64Array.from([BigInt(maxDetections)]), [1]),
    iou_threshold: new Ort.Tensor("float32", new Float32Array([iouThreshold]), [1]),
  };

  const output = await detector.session.run(feeds);
  const boxTensor = output.selectedBoxes ?? output["selectedBoxes"] ?? Object.values(output)[0];
  const scoreTensor = output.selectedScores ?? output["selectedScores"] ?? null;
  if (!boxTensor) return [];

  const boxes = Array.from(boxTensor.data || []);
  const scores = scoreTensor ? Array.from(scoreTensor.data || []) : null;
  const stride = 16;
  const results = [];

  for (let i = 0; i + 3 < boxes.length; i += stride) {
    const topY = Number(boxes[i]);
    const topX = Number(boxes[i + 1]);
    const botY = Number(boxes[i + 2]);
    const botX = Number(boxes[i + 3]);

    const scoreRaw = scores ? Number(scores[Math.floor(i / stride)] ?? 0) : minConfidence;
    const score = scores ? scoreRaw : 0.95;

    if (scores && (!Number.isFinite(score) || score < minConfidence)) continue;
    if (![topY, topX, botY, botX].every(Number.isFinite)) continue;

    // Map normalized [0,1] in 128x128 back through letterbox -> source region -> full image
    const lx1 = Math.min(topX, botX) * 128;
    const ly1 = Math.min(topY, botY) * 128;
    const lx2 = Math.max(topX, botX) * 128;
    const ly2 = Math.max(topY, botY) * 128;

    const x1 = Math.max(0, Math.min(W, sx + ((lx1 - dx) / dw) * sw));
    const y1 = Math.max(0, Math.min(H, sy + ((ly1 - dy) / dh) * sh));
    const x2 = Math.max(0, Math.min(W, sx + ((lx2 - dx) / dw) * sw));
    const y2 = Math.max(0, Math.min(H, sy + ((ly2 - dy) / dh) * sh));

    if (x2 - x1 < 8 || y2 - y1 < 8) continue;
    if (!(0 <= x1 && x1 < x2 && x2 <= W && 0 <= y1 && y1 < y2 && y2 <= H)) continue;

    results.push({
      source_id: "face_000",
      entity: "FACE",
      score: scores ? score : 0.92,
      bbox: [x1, y1, x2, y2],
      decision_source: "face_detector",
      redaction_style: redactionStyle,
    });
  }
  return results;
}

/**
 * Finds the tight bounding box of non-uniform content (trims white/black scan borders)
 * so portrait scans of landscape ID cards zoom directly onto the card.
 */
function _findContentBounds(imageBitmapOrCanvas, W, H) {
  try {
    const sw = Math.min(160, W);
    const sh = Math.min(160, H);
    const c = new OffscreenCanvas(sw, sh);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imageBitmapOrCanvas, 0, 0, sw, sh);
    const data = ctx.getImageData(0, 0, sw, sh).data;

    let minX = sw, minY = sh, maxX = -1, maxY = -1;
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const i = (y * sw + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const isWhiteMargin = r > 238 && g > 238 && b > 238;
        const isBlackMargin = r < 14 && g < 14 && b < 14;
        if (!isWhiteMargin && !isBlackMargin) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX <= minX || maxY <= minY) return [0, 0, W, H];
    const x1 = Math.max(0, Math.floor((minX / sw) * W) - 4);
    const y1 = Math.max(0, Math.floor((minY / sh) * H) - 4);
    const x2 = Math.min(W, Math.ceil(((maxX + 1) / sw) * W) + 4);
    const y2 = Math.min(H, Math.ceil(((maxY + 1) / sh) * H) + 4);
    if (x2 - x1 < W * 0.25 || y2 - y1 < H * 0.15) return [0, 0, W, H];
    return [x1, y1, x2, y2];
  } catch {
    return [0, 0, W, H];
  }
}

/**
 * Runs multi-scale face detection on an ImageBitmap or Canvas
 */
export async function runFaceDetection(imageBitmapOrCanvas, options = {}) {
  const minConfidence = options.minConfidence ?? FACE_DEFAULT_MIN_CONF;
  const iouThreshold = options.iouThreshold ?? FACE_DEFAULT_IOU;
  const maxDetections = options.maxDetections ?? FACE_DEFAULT_MAX_DETECTIONS;
  const redactionStyle = options.redactionStyle || "blur";

  const detector = await loadFaceDetector(options);
  if (!detector?.session) return [];

  const W = Number(imageBitmapOrCanvas.width || 0);
  const H = Number(imageBitmapOrCanvas.height || 0);
  if (!W || !H) throw new Error("Invalid image dimensions for face detection");

  const opts = { minConfidence, iouThreshold, maxDetections, redactionStyle, filter: null };
  const detections = [];

  // Trim white/black scan margins when present
  const [cx1, cy1, cx2, cy2] = _findContentBounds(imageBitmapOrCanvas, W, H);
  const cW = cx2 - cx1;
  const cH = cy2 - cy1;

  // Pass 1: Full image (letterboxed) + trimmed content box if margins were significant
  detections.push(...(await _detectRegion(detector, imageBitmapOrCanvas, 0, 0, W, H, W, H, opts)));
  if (detections.length === 0 && (cW < W * 0.88 || cH < H * 0.88)) {
    detections.push(...(await _detectRegion(detector, imageBitmapOrCanvas, cx1, cy1, cW, cH, W, H, opts)));
  }

  // Pass 2: Overlapping 2x2 tiles over content bounds
  const tileW = Math.round(cW * 0.6);
  const tileH = Math.round(cH * 0.6);
  const xOffsets = [cx1, Math.max(cx1, cx2 - tileW)];
  const yOffsets = [cy1, Math.max(cy1, cy2 - tileH)];
  if (detections.length === 0) {
    for (const sy of yOffsets) {
      for (const sx of xOffsets) {
        detections.push(...(await _detectRegion(detector, imageBitmapOrCanvas, sx, sy, tileW, tileH, W, H, opts)));
      }
    }
  }

  // Pass 2b: 3x3 overlapping tiles over content bounds
  if (detections.length === 0) {
    const t3W = Math.round(cW * 0.42);
    const t3H = Math.round(cH * 0.42);
    const x3 = [cx1, Math.round(cx1 + (cW - t3W) / 2), Math.max(cx1, cx2 - t3W)];
    const y3 = [cy1, Math.round(cy1 + (cH - t3H) / 2), Math.max(cy1, cy2 - t3H)];
    for (const sy of y3) {
      for (const sx of x3) {
        detections.push(...(await _detectRegion(detector, imageBitmapOrCanvas, sx, sy, t3W, t3H, W, H, opts)));
      }
    }
  }

  // Pass 3: If still 0 faces, try 4x4 fine zoom with brightness boost & 0.28 confidence floor
  if (detections.length === 0) {
    const fineOpts = {
      ...opts,
      minConfidence: Math.min(minConfidence, 0.28),
      filter: "brightness(1.18) contrast(1.15)",
    };
    const t4W = Math.max(32, Math.round(cW * 0.32));
    const t4H = Math.max(32, Math.round(cH * 0.32));
    const stepX = Math.max(1, Math.round((cW - t4W) / 3));
    const stepY = Math.max(1, Math.round((cH - t4H) / 3));
    for (let gy = 0; gy < 4; gy++) {
      const sy = Math.min(cy2 - t4H, cy1 + gy * stepY);
      for (let gx = 0; gx < 4; gx++) {
        const sx = Math.min(cx2 - t4W, cx1 + gx * stepX);
        detections.push(...(await _detectRegion(detector, imageBitmapOrCanvas, sx, sy, t4W, t4H, W, H, fineOpts)));
      }
    }
  }

  const kept = _nmsFaceDetections(detections, iouThreshold, maxDetections);
  kept.forEach((d, idx) => {
    d.source_id = `face_${String(idx).padStart(3, "0")}`;
  });

  console.log(`[FACE] Detected ${kept.length} face(s) in image (${W}x${H})`);
  return kept;
}
