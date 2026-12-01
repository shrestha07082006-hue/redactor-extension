/**
 * Offscreen Host for Redactor ML Pipeline
 * Owns WebGPU device adapter, onnxruntime-web, Ettin NER, PaddleOCR, BlazeFace,
 * FastVLM adjudication, and OffscreenCanvas redaction.
 */
// Strip powerPreference on Windows before ORT/Transformers calls requestAdapter (crbug/369219127)
if (
  typeof navigator !== "undefined" &&
  /Windows/i.test(navigator.userAgent || "") &&
  navigator.gpu?.requestAdapter
) {
  const _origRequestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = (options) => {
    if (options && "powerPreference" in options) {
      const { powerPreference: _ignored, ...rest } = options;
      return Object.keys(rest).length ? _origRequestAdapter(rest) : _origRequestAdapter();
    }
    return _origRequestAdapter(options);
  };
}

import { resolveComputeDevice } from "../pipeline/gpu.js";
import {
  runExtensionPipeline,
  reRedactFromFindings,
  runTextNER,
  generateCaptionOnRedactedImage,
  _prewarmModels,
} from "../pipeline/v7-extension.js";

let _lastRedactionContext = null;

console.log("[Redactor Offscreen] Initialized and listening for pipeline tasks.");

function uint8ToBase64(bytes) {
  let binary = "";
  const chunkSize = 8192;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function schedulePrewarm() {
  if (typeof requestIdleCallback !== "undefined") {
    requestIdleCallback(
      () => {
        _prewarmModels().catch(() => {});
      },
      { timeout: 8000 }
    );
  }
}

schedulePrewarm();

const DEFAULT_RECYCLE_AFTER_CAPTURES = 15;
let _completedCaptures = 0;
let _lastGpuEventSeenT = 0;

function maybeRequestRecycle({ options, evidence }) {
  try {
    _completedCaptures++;
    const recycleAfter =
      options && typeof options.recycleAfterCaptures === "number"
        ? options.recycleAfterCaptures
        : DEFAULT_RECYCLE_AFTER_CAPTURES;
    const gpuEvents = evidence?.pipeline_perf?.gpuEvents || [];
    const freshGpuEvents = gpuEvents.filter((e) => Number(e?.t || 0) > _lastGpuEventSeenT);
    for (const e of gpuEvents) {
      const t = Number(e?.t || 0);
      if (Number.isFinite(t) && t > _lastGpuEventSeenT) _lastGpuEventSeenT = t;
    }
    let reason = null;
    if (freshGpuEvents.length > 0) {
      reason = `gpu-event (${freshGpuEvents.map((e) => e.kind).join(",")})`;
    } else if (recycleAfter > 0 && _completedCaptures >= recycleAfter) {
      reason = `capture-count ${_completedCaptures} >= ${recycleAfter}`;
    }
    if (!reason) return;
    setTimeout(() => {
      try {
        chrome.runtime
          .sendMessage({ target: "background", action: "REQUEST_OFFSCREEN_RECYCLE", reason })
          .catch?.(() => {});
      } catch {}
    }, 1500);
  } catch {}
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.target !== "offscreen") return false;

  if (message.action === "GET_DEVICE_INFO") {
    resolveComputeDevice(message.forceTier || null)
      .then((device) => sendResponse({ status: "SUCCESS", device }))
      .catch((err) => sendResponse({ status: "ERROR", error: err.message }));
    return true;
  }

  if (message.action === "RUN_TEXT_NER") {
    (async () => {
      try {
        const result = await runTextNER(message.text || "", message.options || {});
        sendResponse({ status: "SUCCESS", ...result });
      } catch (err) {
        sendResponse({ status: "ERROR", error: err?.message || String(err) });
      }
    })();
    return true;
  }

  if (message.action === "RUN_PIPELINE") {
    const { jobId, imageBytes, options } = message;

    const onProgress = (progress) => {
      chrome.runtime
        .sendMessage({
          target: "ui",
          action: "PIPELINE_PROGRESS",
          jobId,
          progress,
        })
        .catch?.(() => {});
    };

    (async () => {
      try {
        const t0 = performance.now();
        const buffer = new Uint8Array(imageBytes).buffer;
        const pipelineOptions = { ...(options || {}), asyncCaption: false };
        const result = await runExtensionPipeline(buffer, pipelineOptions, onProgress);

        _lastRedactionContext = {
          jobId,
          imageBytes,
          findings: result.evidence?.final_findings || [],
        };

        const outputArrayBuffer = await result.outputBlob.arrayBuffer();
        const outputBase64 = uint8ToBase64(new Uint8Array(outputArrayBuffer));

        maybeRequestRecycle({ options: pipelineOptions, evidence: result.evidence });

        sendResponse({
          status: "SUCCESS",
          jobId,
          outputBase64,
          evidence: result.evidence,
          perceptionPrompt: result.perceptionPrompt,
          computeDevice: result.computeDevice,
          totalTimeMs: Math.round(performance.now() - t0),
        });

        if (options?.asyncCaption) {
          generateCaptionOnRedactedImage(
            new Blob([new Uint8Array(outputArrayBuffer)], { type: "image/png" }),
            result.computeDevice
          )
            .then((caption) =>
              chrome.runtime
                .sendMessage({ target: "ui", action: "CAPTION_RESULT", jobId, caption })
                .catch?.(() => {})
            )
            .catch(() => {});
        }
      } catch (error) {
        console.error(`[Redactor Offscreen] Pipeline error on job ${jobId}:`, error);
        sendResponse({
          status: "ERROR",
          jobId,
          error: error?.message || String(error),
        });
      }
    })();

    return true;
  }

  if (message.action === "RE_REDACT_IMAGE") {
    (async () => {
      try {
        if (!_lastRedactionContext) {
          sendResponse({ status: "ERROR", error: "No cached image available to re-redact" });
          return;
        }
        const t0 = performance.now();
        const buffer = new Uint8Array(_lastRedactionContext.imageBytes).buffer;
        const { outputBlob, imageRedaction } = await reRedactFromFindings(
          buffer,
          _lastRedactionContext.findings,
          message.options || {}
        );
        const outputArrayBuffer = await outputBlob.arrayBuffer();
        const outputBase64 = uint8ToBase64(new Uint8Array(outputArrayBuffer));
        sendResponse({
          status: "SUCCESS",
          jobId: _lastRedactionContext.jobId,
          outputBase64,
          imageRedaction,
          totalTimeMs: Math.round(performance.now() - t0),
        });
      } catch (err) {
        sendResponse({ status: "ERROR", error: err?.message || String(err) });
      }
    })();
    return true;
  }

  return false;
});
