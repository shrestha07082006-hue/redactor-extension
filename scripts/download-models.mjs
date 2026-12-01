import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, renameSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");

const MODEL_FILES = [
  {
    dest: resolve(root, "models/blazeface/blaze.onnx"),
    url: "https://huggingface.co/garavv/blazeface-onnx/resolve/main/blaze.onnx",
  },
  {
    dest: resolve(root, "models/paddleocr/detection/PP-OCRv6_small_det.ort"),
    url: "https://huggingface.co/snowfluke/ppu-paddle-ocr-models/resolve/main/detection/ort/PP-OCRv6_small_det.ort",
  },
  {
    dest: resolve(root, "models/paddleocr/recognition/PP-OCRv6_small_rec.ort"),
    url: "https://huggingface.co/snowfluke/ppu-paddle-ocr-models/resolve/main/recognition/ort/PP-OCRv6_small_rec.ort",
  },
  {
    dest: resolve(root, "models/paddleocr/recognition/ppocrv6_dict.txt"),
    url: "https://huggingface.co/snowfluke/ppu-paddle-ocr-models/resolve/main/recognition/ppocrv6_dict.txt",
  },
];

if (process.argv.includes("--with-ner")) {
  const nerBase = "https://huggingface.co/rulesentry-io/ettin-68m-nemotron-pii-onnx/resolve/main";
  for (const fname of [
    "config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.onnx",
  ]) {
    MODEL_FILES.push({
      dest: resolve(root, "models/ettin-68m-nemotron-pii-onnx", fname),
      url: `${nerBase}/${fname}`,
    });
  }
}

for (const { dest, url } of MODEL_FILES) {
  if (existsSync(dest) && statSync(dest).size > 0) {
    console.log(`[SKIP] ${dest}`);
    continue;
  }
  mkdirSync(dirname(dest), { recursive: true });
  const tmp = `${dest}.tmp.${process.pid}`;
  console.log(`[GET ] ${url}`);
  execFileSync("curl", ["-fsSL", url, "-o", tmp], { stdio: "inherit" });
  renameSync(tmp, dest);
  console.log(`[DONE] ${dest} (${statSync(dest).size} bytes)`);
}

console.log("\n[MODELS READY] Run `npm run build` to bundle into dist/models/.");
