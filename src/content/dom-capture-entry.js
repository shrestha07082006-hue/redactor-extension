/**
 * Read-only DOM Text Capture Content Script (runs in all_frames).
 * Uses Redactor's dom-capture + dom-heuristics + piidetector.js Tier 0.
 */
import { captureDOMSegments, runTier0OnSegments } from "../pipeline/dom-capture.js";
import { associateLabelValues, reconstructDocument } from "../pipeline/dom-heuristics.js";
import piidetector from "../vendor/piidetector.cjs";
const { detectPII, redactPII } = piidetector;

const DETECTOR = { detectPII, redactPII };
const COLLECT_MESSAGE = "__redactor_dom_collect__";
const COLLECT_RESPONSE = "__redactor_dom_response__";
const COLLECT_TIMEOUT_MS = 900;

function isTopFrame() {
  try {
    return typeof window !== "undefined" && window === window.top;
  } catch {
    return false;
  }
}

function captureThisFrame() {
  const rootDoc = typeof document !== "undefined" ? document : null;
  const { segments, skipped } = captureDOMSegments(rootDoc, {
    collectCrossOriginFrames: false,
  });
  const associated = associateLabelValues(segments);
  const { segmentResults, findings } = runTier0OnSegments(associated, DETECTOR);
  const redactedDocument = reconstructDocument(
    segmentResults.map((r) => ({ blockRole: r.segment.blockRole, redactedText: r.redactedText }))
  );
  for (const r of segmentResults) {
    r.segment.text = "";
    r.segment.domPath = "";
  }
  return { segments: segmentResults, findings, redactedDocument, skipped };
}

async function captureAggregated(crossOriginFrames) {
  const local = captureThisFrame();
  const findings = [...local.findings];
  const redactedParts = local.redactedDocument ? [local.redactedDocument] : [];
  const skipped = {
    shadowRootsClosed: local.skipped.shadowRootsClosed,
    iframesCrossOriginUnreachable: 0,
  };
  let frameCount = 1;

  const pending = (crossOriginFrames || []).filter((frame) => {
    try {
      return !!(frame && frame.contentWindow && typeof frame.contentWindow.postMessage === "function");
    } catch {
      return false;
    }
  });

  if (!pending.length) {
    return {
      capturedAt: Date.now(),
      frameCount,
      segmentCount: local.segments.length,
      redactedDocument: redactedParts.join("\n\n"),
      findings,
      skipped,
    };
  }

  const collectId = `collect_${Date.now()}_${Math.floor(Math.random() * 1e6)}`;
  const responses = await new Promise((resolve) => {
    const byId = new Map();
    const onMessage = (event) => {
      try {
        const data = event && event.data;
        if (!data || data.type !== COLLECT_RESPONSE || data.collectId !== collectId) return;
        if (data.result && !byId.has(data.frameToken)) byId.set(data.frameToken, data.result);
      } catch {}
    };
    window.addEventListener("message", onMessage);
    pending.forEach((frame, index) => {
      const frameToken = `frame_${index}`;
      try {
        frame.contentWindow.postMessage({ type: COLLECT_MESSAGE, collectId, frameToken }, "*");
      } catch {}
    });
    setTimeout(() => {
      window.removeEventListener("message", onMessage);
      resolve(byId);
    }, COLLECT_TIMEOUT_MS);
  });

  pending.forEach((frame, index) => {
    const result = responses.get(`frame_${index}`);
    if (!result) {
      skipped.iframesCrossOriginUnreachable += 1;
      return;
    }
    frameCount += 1;
    skipped.shadowRootsClosed += result.skipped ? result.skipped.shadowRootsClosed || 0 : 0;
    if (result.redactedDocument) redactedParts.push(result.redactedDocument);
    for (const f of result.findings || []) findings.push(f);
  });

  return {
    capturedAt: Date.now(),
    frameCount,
    segmentCount: local.segments.length,
    redactedDocument: redactedParts.join("\n\n"),
    findings,
    skipped,
  };
}

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("message", (event) => {
    try {
      const data = event && event.data;
      if (!data || data.type !== COLLECT_MESSAGE || isTopFrame()) return;
      const local = captureThisFrame();
      const payload = {
        type: COLLECT_RESPONSE,
        collectId: data.collectId,
        frameToken: data.frameToken,
        result: {
          redactedDocument: local.redactedDocument,
          findings: local.findings,
          skipped: local.skipped,
        },
      };
      if (event.source && typeof event.source.postMessage === "function") {
        event.source.postMessage(payload, "*");
      } else if (window.parent && typeof window.parent.postMessage === "function") {
        window.parent.postMessage(payload, "*");
      }
    } catch {}
  });
}

if (typeof chrome !== "undefined" && chrome?.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (!message || message.type !== "CAPTURE_DOM_TEXT") return false;
    (async () => {
      try {
        const rootDoc = typeof document !== "undefined" ? document : null;
        const { skipped } = captureDOMSegments(rootDoc, { collectCrossOriginFrames: true });
        const capture = await captureAggregated(skipped.crossOriginFrames);
        sendResponse({ status: "SUCCESS", capture });
      } catch (err) {
        sendResponse({ status: "ERROR", error: err?.message || String(err) });
      }
    })();
    return true;
  });
}
