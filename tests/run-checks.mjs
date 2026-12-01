import fs from "node:fs";
import path from "node:path";

const dist = path.resolve("dist");

if (!fs.existsSync(dist)) {
  console.error("FAIL: dist directory does not exist. Run npm run build first.");
  process.exit(1);
}

const requiredFiles = [
  "manifest.json",
  "popup.html",
  "popup.css",
  "popup.js",
  "background.js",
  "offscreen.html",
  "offscreen.js",
  "dom-capture-entry.js",
  "ort/ort-wasm-simd-threaded.wasm",
  "assets/icon128.png",
  "fonts/material-symbols-outlined.woff2",
  "models/blazeface/blaze.onnx",
  "models/paddleocr/detection/PP-OCRv6_small_det.ort",
  "models/paddleocr/recognition/PP-OCRv6_small_rec.ort",
  "models/paddleocr/recognition/ppocrv6_dict.txt",
];

for (const req of requiredFiles) {
  const full = path.join(dist, req);
  if (!fs.existsSync(full)) {
    console.error(`FAIL: Missing required build artifact: ${req}`);
    process.exit(1);
  }
  console.log(`✓ Found: ${req} (${fs.statSync(full).size} bytes)`);
}

const jsFiles = ["popup.js", "background.js", "offscreen.js", "dom-capture-entry.js"];
const forbiddenPatterns = [
  { re: /from\s+["']node:fs["']|import\(["']node:fs/, name: "node:fs" },
  { re: /from\s+["']node:path["']|import\(["']node:path/, name: "node:path" },
  { re: /from\s+["']onnxruntime-node["']|require\(["']onnxruntime-node/, name: "onnxruntime-node" },
  { re: /from\s+["']sharp["']|require\(["']sharp["']/, name: "sharp" },
  { re: /process\.exit\s*\(/, name: "process.exit" },
];

const foundErrors = [];
for (const js of jsFiles) {
  const content = fs.readFileSync(path.join(dist, js), "utf8");
  const withoutComments = content.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
  for (const { re, name } of forbiddenPatterns) {
    if (re.test(withoutComments)) {
      foundErrors.push(`${js}: Contains forbidden import ${name}`);
    }
  }
}

if (foundErrors.length > 0) {
  console.error("FAIL: Found forbidden imports:", foundErrors);
  process.exit(1);
}

const popupHtml = fs.readFileSync(path.join(dist, "popup.html"), "utf8");
if (/<script(?![^>]*\bsrc=)[^>]*>/i.test(popupHtml)) {
  console.error("FAIL: popup.html contains an inline <script> block (MV3 CSP violation).");
  process.exit(1);
}
if (/https:\/\/cdn\.tailwindcss\.com/i.test(popupHtml)) {
  console.error("FAIL: popup.html references external Tailwind CDN.");
  process.exit(1);
}

const manifest = JSON.parse(fs.readFileSync(path.join(dist, "manifest.json"), "utf8"));
if (manifest.manifest_version !== 3) {
  console.error("FAIL: manifest_version is not 3.");
  process.exit(1);
}

console.log(`✓ Manifest V3 validated: "${manifest.name}" v${manifest.version}`);
console.log("✓ MV3 CSP check passed (zero inline/CDN scripts).");
console.log("[VERIFICATION PASSED]");
