/**
 * Multi-method on-device QR & 2D Barcode Detector:
 * 1. Native Chrome/Brave BarcodeDetector (qr_code, aztec, data_matrix, pdf417)
 * 2. Local-adaptive 1:1:3:1:1 finder-pattern scanner (handles lighting gradients & dense QR)
 * 3. Isotropic 2D high-frequency square texture detector (handles ultra-dense/compressed
 *    Aadhaar/UPI/DataMatrix codes where individual finder modules are < 1.5px)
 */

function _iou(a, b) {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (!inter) return 0;
  const ua = (a[2] - a[0]) * (a[3] - a[1]);
  const ub = (b[2] - b[0]) * (b[3] - b[1]);
  return ua + ub - inter > 0 ? inter / (ua + ub - inter) : 0;
}

function _isFinderRatio(counts) {
  const total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
  if (total < 7) return false;
  const mod = total / 7;
  const tol = mod * 0.58;
  return (
    Math.abs(counts[0] - mod) <= tol &&
    Math.abs(counts[1] - mod) <= tol &&
    Math.abs(counts[2] - 3 * mod) <= tol * 3 &&
    Math.abs(counts[3] - mod) <= tol &&
    Math.abs(counts[4] - mod) <= tol
  );
}

function _scanVertical(isDark, x, cy, height, maxHalf) {
  if (!isDark(x, cy)) return null;
  let y = cy;
  let c2 = 0;
  while (y >= 0 && isDark(x, y) && c2 < maxHalf) { c2++; y--; }
  let yTop = y;
  let c1 = 0;
  while (yTop >= 0 && !isDark(x, yTop) && c1 < maxHalf) { c1++; yTop--; }
  let c0 = 0;
  while (yTop >= 0 && isDark(x, yTop) && c0 < maxHalf) { c0++; yTop--; }

  y = cy + 1;
  while (y < height && isDark(x, y) && c2 < maxHalf) { c2++; y++; }
  let yBot = y;
  let c3 = 0;
  while (yBot < height && !isDark(x, yBot) && c3 < maxHalf) { c3++; yBot++; }
  let c4 = 0;
  while (yBot < height && isDark(x, yBot) && c4 < maxHalf) { c4++; yBot++; }

  if (!c0 || !c1 || !c2 || !c3 || !c4) return null;
  return [c0, c1, c2, c3, c4];
}

/**
 * Local-adaptive 1:1:3:1:1 QR finder-pattern detector on grayscale image.
 */
export function _detectQrByFinderPatterns(gray, width, height) {
  if (!gray || width < 21 || height < 21) return [];

  // Compute local block mean (16x16 blocks) so shadows/gradients never break binarization
  const blk = 16;
  const bw = Math.ceil(width / blk);
  const bh = Math.ceil(height / blk);
  const blkMean = new Float32Array(bw * bh);
  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      let sum = 0;
      let cnt = 0;
      const yEnd = Math.min(height, (by + 1) * blk);
      const xEnd = Math.min(width, (bx + 1) * blk);
      for (let y = by * blk; y < yEnd; y++) {
        const row = y * width;
        for (let x = bx * blk; x < xEnd; x++) {
          sum += gray[row + x];
          cnt++;
        }
      }
      blkMean[by * bw + bx] = cnt > 0 ? (sum / cnt) * 0.94 : 128;
    }
  }

  const isDark = (x, y) => {
    const bx = Math.min(bw - 1, x >> 4);
    const by = Math.min(bh - 1, y >> 4);
    return gray[y * width + x] < blkMean[by * bw + bx];
  };

  const candidates = [];
  const step = width > 700 || height > 700 ? 3 : 2;

  for (let y = 0; y < height; y += step) {
    const counts = [0, 0, 0, 0, 0];
    let state = 0;
    let x = 0;
    while (x < width) {
      const dark = isDark(x, y);
      if (state === 0) {
        if (dark) counts[0]++;
        else if (counts[0] > 0) { state = 1; counts[1] = 1; }
      } else if (state === 1) {
        if (!dark) counts[1]++;
        else { state = 2; counts[2] = 1; }
      } else if (state === 2) {
        if (dark) counts[2]++;
        else { state = 3; counts[3] = 1; }
      } else if (state === 3) {
        if (!dark) counts[3]++;
        else { state = 4; counts[4] = 1; }
      } else if (state === 4) {
        if (dark) counts[4]++;
        else {
          if (_isFinderRatio(counts)) {
            const total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
            const cx = x - counts[4] - counts[3] - counts[2] / 2;
            const mod = total / 7;
            const vx = Math.max(0, Math.min(width - 1, Math.round(cx)));
            const vCounts = _scanVertical(isDark, vx, y, height, Math.round(total * 1.4));
            if (vCounts && _isFinderRatio(vCounts)) {
              candidates.push({ cx, cy: y, mod });
            }
          }
          counts[0] = counts[2];
          counts[1] = counts[3];
          counts[2] = counts[4];
          counts[3] = 1;
          counts[4] = 0;
          state = 3;
        }
      }
      x++;
    }
  }

  const clusters = [];
  for (const c of candidates) {
    let matched = null;
    for (const cl of clusters) {
      if (Math.hypot(cl.cx - c.cx, cl.cy - c.cy) <= Math.max(cl.mod, c.mod) * 4.5) {
        matched = cl;
        break;
      }
    }
    if (matched) {
      const n = matched.n + 1;
      matched.cx = (matched.cx * matched.n + c.cx) / n;
      matched.cy = (matched.cy * matched.n + c.cy) / n;
      matched.mod = (matched.mod * matched.n + c.mod) / n;
      matched.n = n;
    } else {
      clusters.push({ cx: c.cx, cy: c.cy, mod: c.mod, n: 1 });
    }
  }

  const strong = clusters.filter((c) => c.n >= 2);
  if (strong.length < 3) return [];

  const boxes = [];
  for (let i = 0; i < strong.length; i++) {
    for (let j = i + 1; j < strong.length; j++) {
      for (let k = j + 1; k < strong.length; k++) {
        const pts = [strong[i], strong[j], strong[k]];
        const avgMod = (pts[0].mod + pts[1].mod + pts[2].mod) / 3;
        const d01 = Math.hypot(pts[0].cx - pts[1].cx, pts[0].cy - pts[1].cy);
        const d12 = Math.hypot(pts[1].cx - pts[2].cx, pts[1].cy - pts[2].cy);
        const d02 = Math.hypot(pts[0].cx - pts[2].cx, pts[0].cy - pts[2].cy);
        const [s1, s2, hyp] = [d01, d12, d02].sort((a, b) => a - b);
        if (s1 < avgMod * 8 || s1 > Math.max(width, height)) continue;
        if (s2 / s1 > 1.45) continue;
        const expectedHyp = Math.SQRT2 * ((s1 + s2) / 2);
        if (hyp < expectedHyp * 0.70 || hyp > expectedHyp * 1.35) continue;

        const pad = avgMod * 4.8;
        const x1 = Math.max(0, Math.min(pts[0].cx, pts[1].cx, pts[2].cx) - pad);
        const y1 = Math.max(0, Math.min(pts[0].cy, pts[1].cy, pts[2].cy) - pad);
        const x2 = Math.min(width, Math.max(pts[0].cx, pts[1].cx, pts[2].cx) + pad);
        const y2 = Math.min(height, Math.max(pts[0].cy, pts[1].cy, pts[2].cy) + pad);
        if (x2 - x1 >= 20 && y2 - y1 >= 20) boxes.push([x1, y1, x2, y2]);
      }
    }
  }

  const kept = [];
  for (const box of boxes) {
    if (!kept.some((k) => _iou(k, box) > 0.35)) kept.push(box);
  }
  return kept;
}

/**
 * Isotropic 2D matrix texture detector: finds square regions with dense, balanced
 * horizontal AND vertical high-contrast transitions (catches ultra-dense Aadhaar/UPI/DataMatrix QR).
 */
export function _detectQrByTextureDensity(gray, width, height) {
  if (!gray || width < 64 || height < 64) return [];

  const cell = Math.max(8, Math.min(18, Math.round(Math.min(width, height) / 28)));
  const gw = Math.floor(width / cell);
  const gh = Math.floor(height / cell);
  if (gw < 4 || gh < 4) return [];

  const active = new Uint8Array(gw * gh);
  const edgeDelta = 16;

  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      let hx = 0;
      let vy = 0;
      const x0 = gx * cell;
      const y0 = gy * cell;
      for (let y = y0; y < y0 + cell - 1; y++) {
        const row = y * width;
        for (let x = x0; x < x0 + cell - 1; x++) {
          const v = gray[row + x];
          if (Math.abs(v - gray[row + x + 1]) > edgeDelta) hx++;
          if (Math.abs(v - gray[row + width + x]) > edgeDelta) vy++;
        }
      }
      const area = (cell - 1) * (cell - 1);
      const hxRate = hx / area;
      const vyRate = vy / area;
      const balance = Math.max(hxRate, vyRate) > 0 ? Math.min(hxRate, vyRate) / Math.max(hxRate, vyRate) : 0;
      // QR / 2D barcodes have dense, balanced H and V edges
      if (hxRate >= 0.12 && vyRate >= 0.12 && balance >= 0.52) {
        active[gy * gw + gx] = 1;
      }
    }
  }

  // Connected-components over active cells
  const visited = new Uint8Array(gw * gh);
  const boxes = [];
  const minSide = Math.max(20, Math.min(width, height) * 0.08);
  const maxSide = Math.min(width, height) * 0.48;

  for (let sy = 0; sy < gh; sy++) {
    for (let sx = 0; sx < gw; sx++) {
      const start = sy * gw + sx;
      if (!active[start] || visited[start]) continue;

      const queue = [start];
      visited[start] = 1;
      let minGx = sx, maxGx = sx, minGy = sy, maxGy = sy, count = 0;

      while (queue.length > 0) {
        const idx = queue.pop();
        const cx = idx % gw;
        const cy = (idx / gw) | 0;
        count++;
        if (cx < minGx) minGx = cx;
        if (cx > maxGx) maxGx = cx;
        if (cy < minGy) minGy = cy;
        if (cy > maxGy) maxGy = cy;

        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const nx = cx + dx, ny = cy + dy;
            if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
            const nIdx = ny * gw + nx;
            if (active[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue.push(nIdx);
            }
          }
        }
      }

      const bwPx = (maxGx - minGx + 1) * cell;
      const bhPx = (maxGy - minGy + 1) * cell;
      const boxCells = (maxGx - minGx + 1) * (maxGy - minGy + 1);
      const fillRatio = count / Math.max(1, boxCells);
      const aspect = bwPx / Math.max(1, bhPx);

      if (
        count >= 4 &&
        fillRatio >= 0.36 &&
        aspect >= 0.75 &&
        aspect <= 1.35 &&
        bwPx >= minSide &&
        bhPx >= minSide &&
        bwPx <= maxSide &&
        bhPx <= maxSide
      ) {
        const pad = Math.round(cell * 0.5);
        boxes.push([
          Math.max(0, minGx * cell - pad),
          Math.max(0, minGy * cell - pad),
          Math.min(width, (maxGx + 1) * cell + pad),
          Math.min(height, (maxGy + 1) * cell + pad),
        ]);
      }
    }
  }

  return boxes;
}

/**
 * Runs multi-method QR & 2D barcode detection on an ImageBitmap or Canvas.
 * @returns {Promise<Array>} findings formatted for canvas redaction
 */
export async function runQrDetection(imageBitmapOrCanvas, options = {}) {
  const W = Number(imageBitmapOrCanvas?.width || 0);
  const H = Number(imageBitmapOrCanvas?.height || 0);
  if (!W || !H) return [];

  const redactionStyle = options.redactionStyle || "blur";
  const boxes = [];

  // 1. Native Chrome/Brave BarcodeDetector for all 2D matrix formats
  if (typeof globalThis.BarcodeDetector === "function") {
    try {
      const detector = new globalThis.BarcodeDetector({
        formats: ["qr_code", "aztec", "data_matrix", "pdf417"],
      });
      const detected = await detector.detect(imageBitmapOrCanvas);
      for (const item of detected || []) {
        const b = item?.boundingBox;
        if (!b || b.width <= 0 || b.height <= 0) continue;
        const pad = Math.max(4, Math.round(Math.min(b.width, b.height) * 0.05));
        boxes.push([
          Math.max(0, b.x - pad),
          Math.max(0, b.y - pad),
          Math.min(W, b.x + b.width + pad),
          Math.min(H, b.y + b.height + pad),
        ]);
      }
    } catch (err) {
      console.warn("[QR] BarcodeDetector failed, using fallbacks:", err?.message || err);
    }
  }

  // 2. Pure-JS fallbacks (upscale 2x for small images so dense Aadhaar QR modules are >= 2.5px)
  if (boxes.length === 0 && typeof OffscreenCanvas !== "undefined") {
    try {
      const scale = W < 900 ? 2 : 1;
      const sW = W * scale;
      const sH = H * scale;
      const canvas = new OffscreenCanvas(sW, sH);
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(imageBitmapOrCanvas, 0, 0, sW, sH);
      const data = ctx.getImageData(0, 0, sW, sH).data;
      const gray = new Uint8Array(sW * sH);
      for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
        gray[i] = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      }

      const finderBoxes = _detectQrByFinderPatterns(gray, sW, sH);
      for (const b of finderBoxes) {
        boxes.push([b[0] / scale, b[1] / scale, b[2] / scale, b[3] / scale]);
      }

      if (boxes.length === 0) {
        // Run texture fallback at 1x native resolution so bilinear upscaling
        // does not halve pixel-to-pixel edge contrast on compressed ID photos.
        const nativeCanvas = new OffscreenCanvas(W, H);
        const nativeCtx = nativeCanvas.getContext("2d", { willReadFrequently: true });
        nativeCtx.drawImage(imageBitmapOrCanvas, 0, 0, W, H);
        const nData = nativeCtx.getImageData(0, 0, W, H).data;
        const nGray = new Uint8Array(W * H);
        for (let i = 0, p = 0; i < nGray.length; i++, p += 4) {
          nGray[i] = (nData[p] * 77 + nData[p + 1] * 150 + nData[p + 2] * 29) >> 8;
        }
        boxes.push(..._detectQrByTextureDensity(nGray, W, H));
      }
    } catch (err) {
      console.warn("[QR] Pure-JS fallback failed:", err?.message || err);
    }
  }

  const kept = [];
  for (const box of boxes) {
    if (!kept.some((k) => _iou(k, box) > 0.35)) kept.push(box);
  }

  const findings = kept.map((bbox, idx) => ({
    source_id: `qr_${String(idx).padStart(3, "0")}`,
    entity: "QR_CODE",
    score: 0.96,
    bbox,
    decision_source: "qr_detector",
    redaction_style: redactionStyle,
  }));

  console.log(`[QR] Detected ${findings.length} QR/2D code(s) in image (${W}x${H})`);
  return findings;
}
