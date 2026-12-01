# Redactor — Local PII Privacy Extension

On-device Chrome/Brave MV3 extension for detecting and redacting PII in text and images (WebGPU / WASM) with zero cloud calls.

## Features
- **Text Scanner**: Local regex + checksum validation (credit cards, Aadhaar, PAN, emails, phones, API keys, etc.) and on-device NER.
- **Image Sanitizer**:
  - **Face detection**: Multi-scale BlazeFace ONNX detector.
  - **QR & 2D barcode detection**: Native `BarcodeDetector` + local-adaptive finder-pattern and 2D matrix texture fallbacks.
  - **Text PII**: PaddleOCR PP-OCRv6-small + Ettin-68M NER + deterministic heuristics + FastVLM adjudication.
  - **Irreversible Blur**: Opaque pixelation + padded Gaussian blur with adjustable intensity (`8px`–`64px`) and one-click PNG download.
- **Audit Log**: Local-only redaction history with JSON export.

## Install (Prebuilt)
1. Open `brave://extensions` or `chrome://extensions`.
2. Enable **Developer mode** (top-right).
3. Drag and drop `Redactor-v1.4.2.zip` onto the Extensions page — **or** click **Load unpacked** and select the `dist/` folder.

## Build from Source
```bash
npm install
npm run build
npm run check
npm test
```

## Project Structure
```text
├── build.mjs            # esbuild + Tailwind + asset/model bundler
├── manifest.json        # Chrome MV3 manifest
├── package.json         # Scripts and dependencies
├── tailwind.config.js   # Design tokens & theme config
├── models/              # Bundled local ONNX/ORT models (BlazeFace, PaddleOCR, Ettin)
├── patches/             # patch-package patches for browser ONNX/OpenCV compatibility
├── public/              # Extension icons and local fonts
├── scripts/             # Model download helper
├── src/
│   ├── background/      # MV3 service worker
│   ├── content/         # Read-only DOM capture script
│   ├── offscreen/       # Offscreen ML inference host
│   ├── pipeline/        # Face, QR, OCR, NER, heuristics, safety gates, canvas redactor
│   ├── popup/           # Extension popup UI
│   ├── text/            # Text scanner
│   └── vendor/          # Bundled deterministic PII detector
└── tests/               # Unit tests & MV3 build verification
```
