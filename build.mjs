import * as esbuild from "esbuild";
import { rmSync, mkdirSync, copyFileSync, cpSync, existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname, sep } from "node:path";
import { execFileSync } from "node:child_process";

const root = resolve(import.meta.dirname);
const dist = resolve(root, "dist");
const src = resolve(root, "src");

const buildStamp = `;globalThis.__REDACTOR_BUILD=${JSON.stringify({ time: new Date().toISOString() })};`;

console.log("[BUILD] Cleaning dist directory...");
rmSync(dist, { recursive: true, force: true });
mkdirSync(dist, { recursive: true });

// 1. Bundle JavaScript entry points for browser MV3
const entries = [
  { in: resolve(src, "popup/popup.js"), out: "popup.js", external: ["@huggingface/transformers"] },
  { in: resolve(src, "background/service-worker.js"), out: "background.js" },
  { in: resolve(src, "offscreen/offscreen.js"), out: "offscreen.js" },
  {
    in: resolve(src, "content/dom-capture-entry.js"),
    out: "dom-capture-entry.js",
    external: ["@huggingface/transformers"],
  },
];

for (const { in: entryIn, out, external: extraExternal = [] } of entries) {
  if (!existsSync(entryIn)) {
    console.error(`Missing entry: ${entryIn}`);
    process.exit(1);
  }
  const outfile = resolve(dist, out);
  mkdirSync(dirname(outfile), { recursive: true });

  await esbuild.build({
    entryPoints: [entryIn],
    bundle: true,
    format: "esm",
    platform: "browser",
    target: "es2022",
    outfile,
    sourcemap: false,
    minify: false,
    mainFields: ["module", "browser", "main"],
    conditions: ["browser", "module", "import"],
    external: ["fs", "crypto", "path", "os", "module", "readline", ...extraExternal],
    loader: { ".wasm": "file" },
    footer: { js: buildStamp },
    define: {
      "process.env.NODE_ENV": '"production"',
    },
  });
  console.log(`[BUILD] Bundled: ${entryIn} -> ${outfile}`);
}

// 2. Compile Tailwind CSS offline into dist/popup.css
const tailwindCli = resolve(root, "node_modules/tailwindcss/lib/cli.js");
const tailwindIn = resolve(src, "popup/tailwind.css");
const tailwindOut = resolve(dist, "popup.css");
if (!existsSync(tailwindCli)) {
  console.error("Missing tailwindcss CLI. Run npm install first.");
  process.exit(1);
}
execFileSync(process.execPath, [tailwindCli, "-i", tailwindIn, "-o", tailwindOut, "--minify"], {
  cwd: root,
  stdio: "inherit",
});
console.log(`[BUILD] Compiled Tailwind CSS -> ${tailwindOut}`);

// 3. Copy HTML & manifest
function copyIfExists(srcPath, destPath) {
  if (existsSync(srcPath)) {
    mkdirSync(dirname(destPath), { recursive: true });
    copyFileSync(srcPath, destPath);
    console.log(`[BUILD] Copied: ${srcPath} -> ${destPath}`);
  }
}

copyIfExists(resolve(src, "popup/popup.html"), resolve(dist, "popup.html"));
copyIfExists(resolve(src, "offscreen/offscreen.html"), resolve(dist, "offscreen.html"));
copyIfExists(resolve(root, "manifest.json"), resolve(dist, "manifest.json"));

// 4. Copy icons/assets and local fonts
const assetsSrc = resolve(root, "public/assets");
if (existsSync(assetsSrc)) {
  cpSync(assetsSrc, resolve(dist, "assets"), { recursive: true });
  console.log("[BUILD] Copied public/assets -> dist/assets");
}
const fontsSrc = resolve(root, "public/fonts");
if (existsSync(fontsSrc) && readdirSync(fontsSrc).length > 0) {
  cpSync(fontsSrc, resolve(dist, "fonts"), { recursive: true });
  console.log("[BUILD] Copied public/fonts -> dist/fonts");
}

// 5. Copy only the required ORT WebGPU + WASM runtime binaries to dist/ort/
const ortSrc = resolve(root, "node_modules/onnxruntime-web/dist");
const ortDest = resolve(dist, "ort");
const ortRequired = new Set([
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.jsep.mjs",
]);
if (existsSync(ortSrc)) {
  mkdirSync(ortDest, { recursive: true });
  for (const file of readdirSync(ortSrc)) {
    if (ortRequired.has(file)) {
      copyFileSync(resolve(ortSrc, file), resolve(ortDest, file));
    }
  }
  console.log("[BUILD] Copied required ONNX Runtime Web WASM/WebGPU binaries -> dist/ort/");
}

// 6. Copy local models if downloaded into models/
const modelDirs = ["paddleocr", "blazeface", "ettin-68m-nemotron-pii-onnx", "onnx-community"];
for (const sub of modelDirs) {
  const srcSub = resolve(root, "models", sub);
  if (existsSync(srcSub)) {
    const filterOpts =
      sub === "ettin-68m-nemotron-pii-onnx"
        ? { filter: (s) => !s.endsWith(`${srcSub}${sep}onnx`) && !s.startsWith(`${srcSub}${sep}onnx${sep}`) }
        : {};
    cpSync(srcSub, resolve(dist, "models", sub), { recursive: true, dereference: true, ...filterOpts });
    console.log(`[BUILD] Copied models/${sub} -> dist/models/${sub}`);
  }
}

// 7. Patch CDN strings in bundles to chrome.runtime.getURL("ort/") for MV3 CSP
for (const fname of ["offscreen.js", "popup.js"]) {
  const fpath = resolve(dist, fname);
  if (existsSync(fpath)) {
    let c = readFileSync(fpath, "utf8");
    const replacement = '(typeof chrome!=="undefined"&&chrome?.runtime?.getURL?chrome.runtime.getURL("ort/"):"ort/")';
    c = c.replaceAll('`https://cdn.jsdelivr.net/npm/onnxruntime-web@${version2}/dist/`', replacement);
    c = c.replaceAll('`https://cdn.jsdelivr.net/npm/onnxruntime-web@${version}/dist/`', replacement);
    c = c.replaceAll('`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ONNX_ENV.versions.web}/dist/`', replacement);
    c = c.replaceAll('`ort@${version2}/dist/`', replacement);
    c = c.replaceAll('`ort@${version}/dist/`', replacement);
    c = c.replaceAll('`ort@${ONNX_ENV.versions.web}/dist/`', replacement);
    writeFileSync(fpath, c, "utf8");
  }
}

console.log("\n[BUILD SUCCESS] Chrome extension ready to load in: " + dist);
