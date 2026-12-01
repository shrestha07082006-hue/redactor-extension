import test from "node:test";
import assert from "node:assert/strict";

import { classifyGpuTier } from "../src/pipeline/gpu.js";
import {
  extractSensitiveFieldCandidates,
  extractLabelValueSameLine,
  extractLabelValueVertical,
  buildReadingOrder,
  fuseRedactionCandidates,
  resolveSensitiveValueBBox,
} from "../src/pipeline/heuristics.js";
import {
  extractJsonObject,
  validateFastVLMRedactionOutput,
  adjudicateOrFallback,
} from "../src/pipeline/safety.js";
import { _iou, _nmsFaceDetections } from "../src/pipeline/face.js";
import { _detectQrByFinderPatterns, _detectQrByTextureDensity } from "../src/pipeline/qr.js";
import { clampBBox, uniqueRedactionRegions } from "../src/pipeline/canvas-redactor.js";

test("GPU Classifier: detects dedicated NVIDIA RTX 4050", () => {
  const info = {
    vendor: "nvidia",
    description: "NVIDIA GeForce RTX 4050 Laptop GPU",
    architecture: "ada lovelace",
  };
  const tier = classifyGpuTier(info);
  assert.equal(tier, "dedicated");
});

test("GPU Classifier: detects integrated AMD Radeon 740M", () => {
  const info = {
    vendor: "amd",
    description: "AMD Radeon 740M Graphics",
    architecture: "rdna3",
  };
  const tier = classifyGpuTier(info);
  assert.equal(tier, "integrated");
});

test("GPU Classifier: falls back to CPU when adapter is fallback", () => {
  const info = { vendor: "", description: "Software Rasterizer" };
  const tier = classifyGpuTier(info, true);
  assert.equal(tier, "cpu");
});

test("Heuristics: extracts sensitive field phone and email", () => {
  const ocr = {
    text: "Email: user@example.com Phone: 9876543210",
    items: [
      { id: "ocr_0", text: "Email: user@example.com", bbox: [10, 10, 200, 30], confidence: 0.95 },
      { id: "ocr_1", text: "Phone: 9876543210", bbox: [10, 40, 200, 60], confidence: 0.98 },
    ],
  };
  const candidates = extractSensitiveFieldCandidates(ocr);
  assert.ok(candidates.length >= 2, "Expected at least 2 sensitive candidates");
  const types = candidates.map((c) => c.field_type);
  assert.ok(types.includes("EMAIL"));
  assert.ok(types.includes("PHONE"));
});

test("Candidate Fusion: merges NER and deterministic candidates", () => {
  const ettinFindings = [
    { entity: "EMAIL", text: "user@example.com", score: 0.92, source_id: "ocr_0", bbox: [50, 10, 190, 30] },
  ];
  const deterministicFindings = [
    { label: "Email", value: "user@example.com", field_type: "EMAIL", confidence: 0.95, ocr_ids: ["ocr_0"], bbox: [10, 10, 200, 30], reason: "same_line" },
  ];
  const fused = fuseRedactionCandidates({ ettinFindings, deterministicFindings });
  assert.equal(fused.length, 1);
  assert.equal(fused[0].candidate_types[0], "EMAIL");
});

test("Safety: extracts JSON object from markdown fenced block", () => {
  const rawText = "Here is the result:\n```json\n{\"caption\": \"A login form with username and password\", \"redactions\": [\"ocr_1\"], \"rejected_candidates\": []}\n```";
  const jsonStr = extractJsonObject(rawText);
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.caption, "A login form with username and password");
  assert.deepEqual(parsed.redactions, ["ocr_1"]);
});

test("Face Detection: NMS correctly suppresses overlapping face detections", () => {
  const dets = [
    { bbox: [100, 100, 200, 200], score: 0.95 },
    { bbox: [105, 105, 195, 195], score: 0.85 }, // High overlap with first
    { bbox: [300, 300, 400, 400], score: 0.90 }, // Disjoint second face
  ];
  const kept = _nmsFaceDetections(dets, 0.3);
  assert.equal(kept.length, 2);
  assert.equal(kept[0].score, 0.95);
  assert.equal(kept[1].score, 0.90);
});

test("Canvas Redactor: clampBBox prevents bounds overflow", () => {
  const bbox = [-10, -5, 510, 310];
  const clamped = clampBBox(bbox, 500, 300, 0);
  assert.deepEqual(clamped.bbox, [0, 0, 500, 300]);
});

test("Safety & Geometry: resolveSensitiveValueBBox resolves exact and proportional sub-bboxes", () => {
  const evidence = {
    ocr: [
      { id: "ocr_0", text: "Bhushan Diwakar", bbox: [100, 50, 300, 90] },
      { id: "ocr_1", text: "DOB : 05/07/2002", bbox: [100, 100, 300, 140] },
    ],
  };
  const bboxExact = resolveSensitiveValueBBox({
    text: "Bhushan Diwakar",
    ocrIds: ["ocr_0"],
    evidence,
  });
  assert.ok(bboxExact, "Expected exact bbox resolution");
  assert.deepEqual(bboxExact, [100, 50, 300, 90]);

  const bboxSub = resolveSensitiveValueBBox({
    text: "05/07/2002",
    ocrIds: ["ocr_1"],
    evidence,
  });
  assert.ok(bboxSub, "Expected sub-bbox resolution");
  assert.ok(bboxSub[0] > 100, "Expected sub-bbox to be shifted past label");
  assert.equal(bboxSub[3], 140);
});

test("Heuristics: detects spaced Aadhaar number and Indian PAN without label", () => {
  const ocr = {
    text: "3225 5728 4087 ABCPE1234F",
    items: [
      { id: "ocr_0", text: "3225 5728 4087", bbox: [150, 260, 420, 295], confidence: 0.96 },
      { id: "ocr_1", text: "ABCPE1234F", bbox: [150, 310, 300, 340], confidence: 0.95 },
    ],
  };
  const candidates = extractSensitiveFieldCandidates(ocr);
  const aadhaar = candidates.find((c) => c.value === "3225 5728 4087");
  const pan = candidates.find((c) => c.value === "ABCPE1234F");
  assert.ok(aadhaar, "Expected spaced Aadhaar number to be detected");
  assert.equal(aadhaar.field_type, "NATIONAL_ID");
  assert.ok(pan, "Expected Indian PAN to be detected");
  assert.equal(pan.field_type, "NATIONAL_ID");
});

test("Heuristics: detects ID card name directly above DOB anchor without Name label", () => {
  const ocr = {
    text: "Government of India Uttam Singh DOB : 02/10/2000",
    items: [
      { id: "ocr_0", text: "Government of India", bbox: [100, 20, 320, 45], confidence: 0.96 },
      { id: "ocr_1", text: "Uttam Singh", bbox: [100, 80, 240, 105], confidence: 0.95 },
      { id: "ocr_2", text: "DOB : 02/10/2000", bbox: [100, 115, 290, 140], confidence: 0.95 },
    ],
  };
  const candidates = extractSensitiveFieldCandidates(ocr);
  const nameCand = candidates.find((c) => c.value === "Uttam Singh");
  const govCand = candidates.find((c) => c.value === "Government of India");
  assert.ok(nameCand, "Expected Uttam Singh above DOB to be detected");
  assert.equal(nameCand.field_type, "NAME");
  assert.equal(govCand, undefined, "Government of India header should not be detected as name");
});

test("Heuristics: detects bilingual PAN card Name and Father's Name vertically", () => {
  const ocr = {
    text: "नाम / Name WARGHUDE ARTI SANJAY पिता का नाम / Father's Name SANJAY RAHAKRUSHNA WARGHUDE",
    items: [
      { id: "ocr_0", text: "नाम / Name", bbox: [40, 100, 140, 120], confidence: 0.94 },
      { id: "ocr_1", text: "WARGHUDE ARTI SANJAY", bbox: [40, 128, 250, 148], confidence: 0.95 },
      { id: "ocr_2", text: "पिता का नाम / Father's Name", bbox: [40, 165, 220, 185], confidence: 0.93 },
      { id: "ocr_3", text: "SANJAY RAHAKRUSHNA WARGHUDE", bbox: [40, 193, 300, 213], confidence: 0.95 },
    ],
  };
  const candidates = extractSensitiveFieldCandidates(ocr);
  assert.ok(candidates.some((c) => c.value === "WARGHUDE ARTI SANJAY" && c.field_type === "NAME"));
  assert.ok(candidates.some((c) => c.value === "SANJAY RAHAKRUSHNA WARGHUDE" && c.field_type === "NAME"));
});

test("QR Detector: texture fallback detects QR code with white center logo", () => {
  const W = 240, H = 240;
  const gray = new Uint8Array(W * H).fill(240);
  for (let y = 100; y < 180; y++) {
    for (let x = 120; x < 200; x++) {
      // Leave a 24x24 white logo hole in the center
      if (x >= 148 && x < 172 && y >= 128 && y < 152) continue;
      const bit = (((x - 120) >> 1) ^ ((y - 100) >> 1) ^ ((x * 5 + y * 11) % 3 === 0 ? 1 : 0)) & 1;
      gray[y * W + x] = bit ? 15 : 235;
    }
  }
  const boxes = _detectQrByTextureDensity(gray, W, H);
  assert.ok(boxes.length >= 1, "Expected QR with center logo hole to be detected");
});

test("QR Detector: detects 3-corner 1:1:3:1:1 QR finder patterns", () => {
  const W = 200, H = 200;
  const gray = new Uint8Array(W * H).fill(255);
  const drawFinder = (ox, oy, mod = 3) => {
    for (let y = 0; y < 7 * mod; y++) {
      for (let x = 0; x < 7 * mod; x++) {
        const mx = Math.floor(x / mod), my = Math.floor(y / mod);
        const isBlack =
          mx === 0 || mx === 6 || my === 0 || my === 6 ||
          (mx >= 2 && mx <= 4 && my >= 2 && my <= 4);
        gray[(oy + y) * W + (ox + x)] = isBlack ? 0 : 255;
      }
    }
  };
  drawFinder(50, 50, 3);
  drawFinder(110, 50, 3);
  drawFinder(50, 110, 3);
  const boxes = _detectQrByFinderPatterns(gray, W, H);
  assert.equal(boxes.length, 1, "Expected 1 QR code bounding box");
  assert.ok(boxes[0][0] <= 55 && boxes[0][2] >= 125);
});

test("QR Detector: texture fallback detects dense 2D matrix block", () => {
  const W = 240, H = 240;
  const gray = new Uint8Array(W * H).fill(240);
  // Draw a dense 60x60 2D matrix block in bottom-right
  for (let y = 120; y < 180; y++) {
    for (let x = 140; x < 200; x++) {
      const bit = (((x - 140) >> 1) ^ ((y - 120) >> 1) ^ ((x * 7 + y * 13) % 3 === 0 ? 1 : 0)) & 1;
      gray[y * W + x] = bit ? 20 : 235;
    }
  }
  const boxes = _detectQrByTextureDensity(gray, W, H);
  assert.ok(boxes.length >= 1, "Expected texture fallback to detect dense QR matrix");
});
