/**
 * Background Service Worker - Chrome MV3
 * Manages offscreen document lifecycle and DOM capture relay.
 */

const OFFSCREEN_DOCUMENT_PATH = "offscreen.html";

async function hasOffscreenDocument() {
  if ("getContexts" in chrome.runtime) {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT"],
      documentUrls: [chrome.runtime.getURL(OFFSCREEN_DOCUMENT_PATH)],
    });
    return contexts.length > 0;
  }
  return false;
}

export async function ensureOffscreenDocument() {
  const existing = await hasOffscreenDocument();
  if (existing) return;

  try {
    await chrome.offscreen.createDocument({
      url: OFFSCREEN_DOCUMENT_PATH,
      reasons: ["WORKERS", "BLOBS"],
      justification: "Local WebGPU/WASM acceleration for on-device PII detection and image redaction",
    });
  } catch (err) {
    if (!err.message?.includes("Only a single offscreen document may be created")) {
      console.error("[Service Worker] Failed to create offscreen document:", err);
      throw err;
    }
  }
}

chrome.runtime.onInstalled.addListener(() => {
  ensureOffscreenDocument().catch(() => {});
});

chrome.runtime.onStartup.addListener(() => {
  ensureOffscreenDocument().catch(() => {});
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.target !== "background") return false;

  if (message.action === "ENSURE_OFFSCREEN") {
    ensureOffscreenDocument()
      .then(() => sendResponse({ status: "SUCCESS" }))
      .catch((err) => sendResponse({ status: "ERROR", error: err.message }));
    return true;
  }

  if (message.action === "REQUEST_DOM_CAPTURE") {
    (async () => {
      try {
        const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
        const tabId = tabs?.[0]?.id;
        if (tabId === undefined || tabId === null) {
          throw new Error("No active tab for DOM capture");
        }
        const res = await chrome.tabs.sendMessage(tabId, { type: "CAPTURE_DOM_TEXT" });
        if (res?.status === "SUCCESS") {
          sendResponse({ status: "SUCCESS", capture: res.capture });
        } else {
          sendResponse({ status: "ERROR", error: res?.error || "DOM capture failed" });
        }
      } catch (err) {
        sendResponse({ status: "ERROR", error: err.message });
      }
    })();
    return true;
  }

  if (message.action === "REQUEST_OFFSCREEN_RECYCLE") {
    (async () => {
      const reason = String(message.reason || "unknown");
      try {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        try {
          await chrome.offscreen.closeDocument();
        } catch (err) {
          console.warn("[Service Worker] Recycle closeDocument:", err?.message || err);
        }
        await ensureOffscreenDocument();
        console.warn(`[RECYCLE] offscreen document recreated (reason: ${reason}).`);
        sendResponse({ status: "SUCCESS", recycled: true });
      } catch (err) {
        console.error("[Service Worker] Recycle failed:", err?.message || err);
        try {
          sendResponse({ status: "ERROR", error: err?.message || String(err) });
        } catch {}
      }
    })();
    return true;
  }

  return false;
});
