/**
 * Redactor Extension Popup Controller
 * Wires Redactor UI to the on-device engines:
 *   - Text: piidetector.js (Tier 0 regex + checksums) + offscreen Ettin 68M NER
 *   - Images: offscreen v7-extension.js (BlazeFace + PaddleOCR + Ettin NER + heuristics + FastVLM + OffscreenCanvas)
 */
import { scanText, redactTextWithPlaceholders, describeDetectionType } from "../text/text-scanner.js";

const STORAGE_KEY_AUDIT = "redactor.auditEntries";
const STORAGE_KEY_SETTINGS = "redactor.settings";
const STORAGE_KEY_THEME = "redactor.theme";
const SAMPLE_TEXT =
  "My card 4111 1111 1111 1111 was charged twice. Here is my config: AKIAIOSFODNN7EXAMPLE.";

const hasExtensionAPIs =
  typeof chrome !== "undefined" && Boolean(chrome?.runtime?.sendMessage);
const hasStorageAPI =
  hasExtensionAPIs && Boolean(chrome?.storage?.local);

// ---------------- DOM Elements ----------------
const tabs = document.querySelectorAll('[role="tab"]');
const panels = document.querySelectorAll('[role="tabpanel"]');
const jumpButtons = document.querySelectorAll("[data-jump-tab]");

const homeBlockedCount = document.getElementById("home-blocked-count");
const homeDeviceSummary = document.getElementById("home-device-summary");
const auditBlockedCount = document.getElementById("audit-blocked-count");
const auditTabLabel = document.getElementById("audit-tab-label");
const auditEntriesEl = document.getElementById("audit-entries");
const auditEmptyState = document.getElementById("audit-empty-state");

const extTextInput = document.getElementById("ext-text-input");
const textStatusPill = document.getElementById("text-status-pill");
const textClipboardWarning = document.getElementById("text-clipboard-warning");
const btnSanitizeText = document.getElementById("btn-ext-sanitize");
const btnResetText = document.getElementById("btn-ext-reset");

const uploadInput = document.getElementById("image-upload-input");
const uploadTitle = document.getElementById("upload-image-title");
const uploadSubtitle = document.getElementById("upload-image-subtitle");
const previewBox = document.getElementById("uploaded-image-preview");
const previewImg = document.getElementById("uploaded-image-img");
const cardHeaderLabel = document.getElementById("id-card-header-label");
const imageEngineStatus = document.getElementById("image-engine-status");
const imagePipelineNote = document.getElementById("image-pipeline-note");
const btnToggleImageView = document.getElementById("btn-toggle-image-view");
const btnUseSanitizedImage = document.getElementById("btn-use-sanitized-image");
const blurStrengthSlider = document.getElementById("blur-strength-slider");
const blurStrengthLabel = document.getElementById("blur-strength-label");

const settingAutoScan = document.getElementById("setting-auto-scan");
const settingStrictId = document.getElementById("setting-strict-id");
const settingStripMetadata = document.getElementById("setting-strip-metadata");
const settingClipboardGuard = document.getElementById("setting-clipboard-guard");

const btnThemeToggle = document.getElementById("btn-theme-toggle");
const themeToggleIcon = document.getElementById("theme-toggle-icon");
const themeToggleLabel = document.getElementById("theme-toggle-label");

// ---------------- State ----------------
let auditEntries = [];
let activeAuditFilter = "all";
let settings = {
  autoScan: true,
  strictIdMode: true,
  stripMetadata: true,
  clipboardGuard: false,
  blurStrength: 28,
};

let originalImageUrl = null;
let sanitizedImageUrl = null;
let sanitizedImageBlob = null;
let lastUploadedFile = null;
let lastRunHadFaceEnabled = true;
let showingSanitizedImage = true;
let activeImageJobId = null;
let reRedactTimer = null;

// ---------------- Storage Helpers ----------------
async function storeGet(key, fallback) {
  if (hasStorageAPI) {
    try {
      const res = await chrome.storage.local.get({ [key]: fallback });
      return res[key];
    } catch {}
  }
  try {
    const raw = window.localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

async function storeSet(key, value) {
  if (hasStorageAPI) {
    try {
      await chrome.storage.local.set({ [key]: value });
      return;
    } catch {}
  }
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {}
}

// ---------------- Tabs ----------------
function activateTab(targetName) {
  tabs.forEach((tab) => {
    const isMatch = tab.dataset.tabTarget === targetName;
    tab.setAttribute("aria-selected", isMatch ? "true" : "false");
    tab.setAttribute("tabindex", isMatch ? "0" : "-1");
    tab.classList.toggle("border-light-primary", isMatch);
    tab.classList.toggle("dark:border-dark-primary", isMatch);
    tab.classList.toggle("text-light-primary", isMatch);
    tab.classList.toggle("dark:text-dark-primary", isMatch);
    tab.classList.toggle("border-transparent", !isMatch);
    tab.classList.toggle("text-light-on-surface-variant", !isMatch);
    tab.classList.toggle("dark:text-dark-on-surface-variant", !isMatch);
  });

  panels.forEach((panel) => {
    const isMatch = panel.id === "panel-" + targetName;
    panel.classList.toggle("hidden", !isMatch);
    panel.classList.toggle("flex", isMatch);
  });
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => activateTab(tab.dataset.tabTarget));
});

jumpButtons.forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.jumpTab));
  btn.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      activateTab(btn.dataset.jumpTab);
    }
  });
});

// ---------------- Audit Log ----------------
function formatTimeNow() {
  try {
    return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  } catch {
    return "just now";
  }
}

function renderAuditLog() {
  const totalCount = auditEntries.length;
  homeBlockedCount.textContent = String(totalCount);
  auditBlockedCount.textContent = String(totalCount);
  auditTabLabel.textContent = `Audit (${totalCount})`;

  auditEntriesEl.querySelectorAll(".history-item").forEach((el) => el.remove());

  const visibleEntries = auditEntries.filter(
    (item) => activeAuditFilter === "all" || item.kind === activeAuditFilter
  );

  if (visibleEntries.length === 0) {
    auditEmptyState.classList.remove("hidden");
    return;
  }

  auditEmptyState.classList.add("hidden");

  for (const item of visibleEntries) {
    const article = document.createElement("article");
    article.dataset.kind = item.kind;
    article.className =
      "history-item bg-light-surface-container-lowest border border-light-outline-variant rounded-md p-gutter-sm flex flex-col gap-gutter-xs dark:bg-dark-surface-container-lowest dark:border-dark-outline-variant";

    const header = document.createElement("header");
    header.className = "flex items-center justify-between gap-gutter-sm";

    const h3 = document.createElement("h3");
    h3.className = "font-title text-title-sm text-light-on-surface dark:text-dark-on-surface";
    h3.textContent = item.title;

    const badge = document.createElement("span");
    badge.className = "font-label text-label-md text-light-primary dark:text-dark-primary";
    badge.textContent = item.method;

    header.append(h3, badge);

    const meta = document.createElement("p");
    meta.className =
      "font-mono text-mono-sm text-light-on-surface-variant tabular-nums dark:text-dark-on-surface-variant";
    meta.textContent = `${item.detail} · ${item.kind} · ${item.time}`;

    article.append(header, meta);
    auditEntriesEl.appendChild(article);
  }
}

async function appendAuditEntries(newItems) {
  if (!newItems.length) return;
  auditEntries = [...newItems, ...auditEntries].slice(0, 100);
  renderAuditLog();
  await storeSet(STORAGE_KEY_AUDIT, auditEntries);
}

const filterChips = document.querySelectorAll(".filter-chip");
filterChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    activeAuditFilter = chip.dataset.filter;
    filterChips.forEach((c) => {
      const active = c === chip;
      c.classList.toggle("bg-light-primary", active);
      c.classList.toggle("text-light-on-primary", active);
      c.classList.toggle("bg-light-surface-container-lowest", !active);
      c.classList.toggle("border", !active);
      c.classList.toggle("border-light-outline-variant", !active);
      c.classList.toggle("text-light-on-surface-variant", !active);
    });
    renderAuditLog();
  });
});

document.getElementById("btn-clear-audit")?.addEventListener("click", async () => {
  auditEntries = [];
  renderAuditLog();
  await storeSet(STORAGE_KEY_AUDIT, auditEntries);
});

document.getElementById("btn-export-audit")?.addEventListener("click", () => {
  const payload = JSON.stringify(
    { exportedAt: new Date().toISOString(), count: auditEntries.length, entries: auditEntries },
    null,
    2
  );
  const blob = new Blob([payload], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `redactor-audit-${Date.now()}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

// ---------------- Text Scanner ----------------
function getEnabledTextRules() {
  const rules = {};
  document.querySelectorAll("[data-text-rule]").forEach((el) => {
    rules[el.dataset.textRule] = Boolean(el.checked);
  });
  return rules;
}

function setStatusPill(kind, label) {
  if (kind === "warn") {
    textStatusPill.className =
      "inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded-full bg-warning-container text-on-warning-container";
  } else {
    textStatusPill.className =
      "inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded-full bg-success-container text-on-success-container dark:bg-dark-primary-container dark:text-dark-on-primary-container";
  }
  textStatusPill.innerHTML = "";
  const span = document.createElement("span");
  span.className = "font-label text-label-sm";
  span.textContent = label;
  textStatusPill.appendChild(span);
}

function updateTextStatus(val, justSanitized) {
  if (justSanitized) {
    setStatusPill("ok", "Sanitized locally");
    return;
  }
  const { detections } = scanText(val, getEnabledTextRules());
  const n = detections.length;
  if (n > 0) {
    setStatusPill("warn", `${n} ${n === 1 ? "item" : "items"} found`);
  } else {
    setStatusPill("ok", "No PII found");
  }
}

async function sendToOffscreen(payload, { timeoutMs = 0 } = {}) {
  if (!hasExtensionAPIs) return null;
  await chrome.runtime.sendMessage({ target: "background", action: "ENSURE_OFFSCREEN" });

  const sendWithBootRetry = async () => {
    const maxAttempts = 35;
    for (let i = 0; i < maxAttempts; i++) {
      try {
        return await chrome.runtime.sendMessage({ target: "offscreen", ...payload });
      } catch (err) {
        const msg = String(err?.message || err);
        if (msg.includes("Receiving end does not exist") && i < maxAttempts - 1) {
          await new Promise((r) => setTimeout(r, 200));
          continue;
        }
        throw err;
      }
    }
  };

  if (timeoutMs > 0) {
    return await Promise.race([
      sendWithBootRetry(),
      new Promise((_, reject) =>
        setTimeout(() => reject(new Error(`Offscreen ${payload.action} timed out after ${timeoutMs}ms`)), timeoutMs)
      ),
    ]);
  }
  return await sendWithBootRetry();
}

async function runOffscreenTextNER(text) {
  if (!hasExtensionAPIs || !text.trim()) return [];
  try {
    const res = await sendToOffscreen(
      { action: "RUN_TEXT_NER", text },
      { timeoutMs: 8000 }
    );
    if (res?.status === "SUCCESS" && Array.isArray(res.detections)) {
      return res.detections;
    }
  } catch {}
  return [];
}

extTextInput.addEventListener("input", () => {
  textClipboardWarning.classList.add("hidden");
  updateTextStatus(extTextInput.value, false);
});

document.querySelectorAll("[data-text-rule]").forEach((checkbox) => {
  checkbox.addEventListener("change", () => updateTextStatus(extTextInput.value, false));
});

btnSanitizeText.addEventListener("click", async () => {
  const raw = extTextInput.value;
  if (!raw.trim()) return;

  const rules = getEnabledTextRules();
  const labelEl = btnSanitizeText.querySelector("span:last-child");
  const prevLabel = labelEl.textContent;
  btnSanitizeText.disabled = true;

  try {
    let nerDetections = [];
    if (rules.contact !== false || rules.id !== false) {
      labelEl.textContent = "Scanning (NER)…";
      nerDetections = await runOffscreenTextNER(raw);
    }

    const { detections } = scanText(raw, rules, nerDetections);
    const { redactedText, findings } = redactTextWithPlaceholders(raw, detections);

    extTextInput.value = redactedText;
    updateTextStatus(redactedText, true);

    try {
      await navigator.clipboard?.writeText(redactedText);
    } catch {}

    const now = formatTimeNow();
    await appendAuditEntries(
      findings.map((f) => ({
        kind: "prompt",
        title: f.label,
        method: f.method,
        detail: f.placeholder,
        time: now,
      }))
    );

    labelEl.textContent = findings.length ? "Sanitized & copied" : "Clean (copied)";
    setTimeout(() => {
      labelEl.textContent = prevLabel;
    }, 1500);
  } finally {
    btnSanitizeText.disabled = false;
  }
});

function clearTextSection() {
  extTextInput.value = "";
  textClipboardWarning.classList.add("hidden");
  updateTextStatus("", false);
}

btnResetText.addEventListener("click", clearTextSection);
document.getElementById("btn-text-clear")?.addEventListener("click", clearTextSection);

async function pasteFromClipboard(switchToTextTab) {
  try {
    if (navigator.clipboard?.readText) {
      const clip = await navigator.clipboard.readText();
      if (clip && clip.trim()) {
        extTextInput.value = clip;
        if (settings.clipboardGuard) {
          const { detections } = scanText(clip, { id: false, credentials: false, contact: false, api: true });
          textClipboardWarning.classList.toggle("hidden", detections.length === 0);
        }
      }
    }
  } catch {}
  updateTextStatus(extTextInput.value, false);
  if (switchToTextTab) activateTab("text");
}

document.getElementById("btn-home-paste-clipboard")?.addEventListener("click", () => pasteFromClipboard(true));
document.getElementById("btn-text-paste-clipboard")?.addEventListener("click", () => pasteFromClipboard(false));

// ---------------- Image Sanitizer ----------------
function describeBlurStrength(val) {
  const n = Math.max(8, Math.min(64, Number(val) || 28));
  if (n < 16) return `${n} px · Light`;
  if (n < 32) return `${n} px · Strong`;
  if (n < 50) return `${n} px · Heavy`;
  return `${n} px · Maximum`;
}

function updateBlurSliderUI(val) {
  const n = Math.max(8, Math.min(64, Number(val) || 28));
  if (blurStrengthSlider) blurStrengthSlider.value = String(n);
  if (blurStrengthLabel) blurStrengthLabel.textContent = describeBlurStrength(n);
}

function getBlurOptions() {
  const sigma = Math.max(8, Math.min(64, Number(settings.blurStrength) || 28));
  return {
    textBlurSigma: sigma,
    faceBlurSigma: Math.round(sigma * 1.25),
  };
}

function getImageCategories() {
  const categories = {};
  document.querySelectorAll("[data-id-toggle]").forEach((el) => {
    categories[el.dataset.idToggle] = Boolean(el.checked);
  });
  return categories;
}

function setImagePreviewMode(showSanitized) {
  showingSanitizedImage = showSanitized;
  if (showSanitized && sanitizedImageUrl) {
    previewImg.src = sanitizedImageUrl;
    btnToggleImageView.textContent = "Redacted";
  } else if (originalImageUrl) {
    previewImg.src = originalImageUrl;
    btnToggleImageView.textContent = "Original";
  }
}

btnToggleImageView?.addEventListener("click", () => {
  setImagePreviewMode(!showingSanitizedImage);
});

function formatStageLabel(progress) {
  if (!progress?.stage) return "PROCESSING";
  if (progress.stage === "FACE") return "FACE-DETECT";
  if (progress.stage === "OCR") return "PADDLE-OCR";
  if (progress.stage === "NER") return "ETTIN-NER";
  if (progress.stage === "HEURISTICS") return "HEURISTICS";
  if (progress.stage === "FASTVLM") return "FASTVLM-0.5B";
  if (progress.stage === "REDACT") return "REDACTING";
  return progress.stage;
}

if (hasExtensionAPIs) {
  chrome.runtime.onMessage.addListener((message) => {
    if (message?.target !== "ui") return;
    if (message.action === "PIPELINE_PROGRESS" && message.jobId === activeImageJobId) {
      imageEngineStatus.textContent = formatStageLabel(message.progress);
    }
  });
}

async function processImageFile(file) {
  if (!file) return;
  lastUploadedFile = file;

  if (originalImageUrl) URL.revokeObjectURL(originalImageUrl);
  if (sanitizedImageUrl) URL.revokeObjectURL(sanitizedImageUrl);
  originalImageUrl = URL.createObjectURL(file);
  sanitizedImageUrl = null;
  sanitizedImageBlob = null;
  syncDownloadButtonState();

  uploadTitle.textContent = file.name;
  uploadSubtitle.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB · scanning locally…`;
  cardHeaderLabel.textContent = file.name.toUpperCase();
  previewImg.src = originalImageUrl;
  previewBox.classList.remove("hidden");
  btnToggleImageView.classList.add("hidden");
  imagePipelineNote.classList.add("hidden");
  imageEngineStatus.textContent = "STARTING…";
  activateTab("images");

  if (!hasExtensionAPIs) {
    imageEngineStatus.textContent = "PREVIEW";
    uploadSubtitle.textContent = "Open as Chrome extension for on-device ML redaction";
    return;
  }

  const jobId = `job_${Date.now()}`;
  activeImageJobId = jobId;
  btnUseSanitizedImage.disabled = true;

  try {
    const buffer = await file.arrayBuffer();
    const imageBytes = Array.from(new Uint8Array(buffer));
    const categories = getImageCategories();
    lastRunHadFaceEnabled = categories.face !== false;
    const blurOpts = getBlurOptions();

    const response = await sendToOffscreen({
      action: "RUN_PIPELINE",
      jobId,
      imageBytes,
      options: {
        faceEnabled: lastRunHadFaceEnabled,
        fastvlmEnabled: settings.strictIdMode !== false,
        redactionStyle: "blur",
        faceRedactionStyle: "blur",
        textBlurSigma: blurOpts.textBlurSigma,
        faceBlurSigma: blurOpts.faceBlurSigma,
        imageCategories: categories,
      },
    });

    if (!response || response.status !== "SUCCESS" || !response.outputBase64) {
      throw new Error(response?.error || "Image pipeline failed");
    }

    const bin = atob(response.outputBase64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    sanitizedImageBlob = new Blob([bytes], { type: "image/png" });
    sanitizedImageUrl = URL.createObjectURL(sanitizedImageBlob);
    syncDownloadButtonState();

    setImagePreviewMode(true);
    btnToggleImageView.classList.remove("hidden");

    const ev = response.evidence || {};
    const findings = ev.final_findings || [];
    const textCount = ev.image_redaction?.textRegionsRedacted ?? 0;
    const faceCount = ev.image_redaction?.faceRegionsRedacted ?? 0;
    const totalRedacted = Number(textCount) + Number(faceCount);
    const deviceLabel = response.computeDevice?.tier?.toUpperCase() || "LOCAL";

    imageEngineStatus.textContent = `${deviceLabel} · ${response.totalTimeMs || 0}ms`;
    uploadSubtitle.textContent = `${Math.max(1, Math.round(file.size / 1024))} KB · ${totalRedacted} region${totalRedacted === 1 ? "" : "s"} redacted`;

    const typesSummary = [...new Set(findings.map((f) => String(f.entity || f.type || "PII").toUpperCase()))];
    imagePipelineNote.textContent =
      totalRedacted > 0
        ? `Redacted ${totalRedacted} region(s): ${typesSummary.join(", ")}`
        : "No PII or faces detected.";
    imagePipelineNote.classList.remove("hidden");

    if (totalRedacted > 0) {
      const now = formatTimeNow();
      await appendAuditEntries([
        {
          kind: "image",
          title: typesSummary.length ? `${typesSummary.slice(0, 3).join(", ")} redacted` : "Image regions redacted",
          method: `${deviceLabel} OCR + ML`,
          detail: `${file.name} (${totalRedacted})`,
          time: now,
        },
      ]);
    }
  } catch (err) {
    imageEngineStatus.textContent = "ERROR";
    uploadSubtitle.textContent = `Scan failed: ${err?.message || err}`;
  } finally {
    btnUseSanitizedImage.disabled = false;
  }
}

uploadInput?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) void processImageFile(file);
});

async function reRedactLoadedImage() {
  if (!hasExtensionAPIs || !sanitizedImageBlob) return;
  const categories = getImageCategories();
  if (categories.face !== false && !lastRunHadFaceEnabled && lastUploadedFile) {
    await processImageFile(lastUploadedFile);
    return;
  }
  const blurOpts = getBlurOptions();
  try {
    const response = await sendToOffscreen({
      action: "RE_REDACT_IMAGE",
      options: {
        redactionStyle: "blur",
        faceRedactionStyle: "blur",
        textBlurSigma: blurOpts.textBlurSigma,
        faceBlurSigma: blurOpts.faceBlurSigma,
        imageCategories: categories,
      },
    });
    if (response?.status === "SUCCESS" && response.outputBase64) {
      const bin = atob(response.outputBase64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      if (sanitizedImageUrl) URL.revokeObjectURL(sanitizedImageUrl);
      sanitizedImageBlob = new Blob([bytes], { type: "image/png" });
      sanitizedImageUrl = URL.createObjectURL(sanitizedImageBlob);
      syncDownloadButtonState();
      setImagePreviewMode(true);
    }
  } catch {}
}

blurStrengthSlider?.addEventListener("input", () => {
  const nextVal = Math.max(8, Math.min(64, Number(blurStrengthSlider.value) || 28));
  settings.blurStrength = nextVal;
  updateBlurSliderUI(nextVal);
  if (sanitizedImageBlob) {
    clearTimeout(reRedactTimer);
    reRedactTimer = setTimeout(() => {
      void reRedactLoadedImage();
    }, 80);
  }
});

blurStrengthSlider?.addEventListener("change", () => {
  const nextVal = Math.max(8, Math.min(64, Number(blurStrengthSlider.value) || 28));
  settings.blurStrength = nextVal;
  updateBlurSliderUI(nextVal);
  void storeSet(STORAGE_KEY_SETTINGS, settings);
  if (sanitizedImageBlob) {
    clearTimeout(reRedactTimer);
    void reRedactLoadedImage();
  }
});

document.querySelectorAll("[data-id-toggle]").forEach((el) => {
  el.addEventListener("change", () => {
    if (sanitizedImageBlob) void reRedactLoadedImage();
  });
});

const btnDownloadSanitizedImage = document.getElementById("btn-download-sanitized-image");
const downloadSanitizedLabel = document.getElementById("download-sanitized-label");

function syncDownloadButtonState() {
  if (!downloadSanitizedLabel) return;
  downloadSanitizedLabel.textContent = sanitizedImageBlob ? "Download" : "Upload first";
}
syncDownloadButtonState();

btnDownloadSanitizedImage?.addEventListener("click", () => {
  if (!sanitizedImageBlob || !sanitizedImageUrl) {
    uploadInput?.click();
    return;
  }
  const a = document.createElement("a");
  a.href = sanitizedImageUrl;
  a.download = `redacted-${Date.now()}.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();

  if (downloadSanitizedLabel) {
    downloadSanitizedLabel.textContent = "Downloaded";
    setTimeout(() => {
      syncDownloadButtonState();
    }, 1600);
  }
});

btnUseSanitizedImage?.addEventListener("click", async () => {
  if (!sanitizedImageBlob) {
    uploadInput?.click();
    return;
  }
  const labelSpan = btnUseSanitizedImage.querySelector("span");
  let copied = false;
  try {
    if (navigator.clipboard?.write && typeof ClipboardItem !== "undefined") {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": sanitizedImageBlob })]);
      copied = true;
    }
  } catch {}

  if (!copied) {
    const a = document.createElement("a");
    a.href = sanitizedImageUrl;
    a.download = `sanitized-${Date.now()}.png`;
    a.click();
  }

  labelSpan.textContent = copied ? "Copied sanitized PNG" : "Downloaded sanitized PNG";
  setTimeout(() => {
    labelSpan.textContent = "Use sanitized image";
  }, 1600);
});

// ---------------- Settings & Vault ----------------
async function saveSettings() {
  settings = {
    ...settings,
    autoScan: Boolean(settingAutoScan?.checked),
    strictIdMode: Boolean(settingStrictId?.checked),
    stripMetadata: Boolean(settingStripMetadata?.checked),
    clipboardGuard: Boolean(settingClipboardGuard?.checked),
  };
  await storeSet(STORAGE_KEY_SETTINGS, settings);
}

[settingAutoScan, settingStrictId, settingStripMetadata, settingClipboardGuard].forEach((el) => {
  el?.addEventListener("change", () => void saveSettings());
});

document.getElementById("btn-reset-vault")?.addEventListener("click", async () => {
  auditEntries = [];
  renderAuditLog();
  await storeSet(STORAGE_KEY_AUDIT, []);
  const purgeBtn = document.getElementById("btn-reset-vault");
  const span = purgeBtn.querySelector("span");
  span.textContent = "Vault cleared";
  setTimeout(() => {
    span.textContent = "Purge vault";
  }, 1600);
});

// ---------------- Theme Toggle ----------------
function setTheme(mode) {
  const isDark = mode === "dark";
  document.documentElement.classList.toggle("dark", isDark);
  if (btnThemeToggle) {
    btnThemeToggle.setAttribute("aria-pressed", isDark ? "true" : "false");
    btnThemeToggle.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
  }
  if (themeToggleIcon) themeToggleIcon.textContent = isDark ? "dark_mode" : "light_mode";
  if (themeToggleLabel) themeToggleLabel.textContent = isDark ? "Dark" : "Light";
  void storeSet(STORAGE_KEY_THEME, mode);
}

btnThemeToggle?.addEventListener("click", () => {
  const isCurrentlyDark = document.documentElement.classList.contains("dark");
  const nextMode = isCurrentlyDark ? "light" : "dark";
  const rect = btnThemeToggle.getBoundingClientRect();
  const x = rect.left + rect.width / 2;
  const y = rect.top + rect.height / 2;
  const endRadius = Math.hypot(
    Math.max(x, window.innerWidth - x),
    Math.max(y, window.innerHeight - y)
  );

  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    setTheme(nextMode);
    return;
  }

  if (typeof document.startViewTransition === "function") {
    const transition = document.startViewTransition(() => setTheme(nextMode));
    transition.ready
      .then(() => {
        document.documentElement.animate(
          {
            clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${endRadius}px at ${x}px ${y}px)`],
          },
          {
            duration: 600,
            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
            pseudoElement: "::view-transition-new(root)",
          }
        );
      })
      .catch(() => {});
    return;
  }

  setTheme(nextMode);
});

// ---------------- Init ----------------
async function init() {
  const [savedTheme, savedAudit, savedSettings] = await Promise.all([
    storeGet(STORAGE_KEY_THEME, "dark"),
    storeGet(STORAGE_KEY_AUDIT, []),
    storeGet(STORAGE_KEY_SETTINGS, settings),
  ]);

  setTheme(savedTheme === "light" ? "light" : "dark");
  auditEntries = Array.isArray(savedAudit) ? savedAudit : [];
  renderAuditLog();

  if (savedSettings && typeof savedSettings === "object") {
    settings = { ...settings, ...savedSettings };
  }
  if (settingAutoScan) settingAutoScan.checked = Boolean(settings.autoScan);
  if (settingStrictId) settingStrictId.checked = Boolean(settings.strictIdMode);
  if (settingStripMetadata) settingStripMetadata.checked = Boolean(settings.stripMetadata);
  if (settingClipboardGuard) settingClipboardGuard.checked = Boolean(settings.clipboardGuard);
  updateBlurSliderUI(settings.blurStrength);

  updateTextStatus(extTextInput.value, false);

  if (hasExtensionAPIs) {
    try {
      const res = await sendToOffscreen({ action: "GET_DEVICE_INFO" }, { timeoutMs: 10000 });
      const label = res?.device?.label;
      if (label && homeDeviceSummary) {
        homeDeviceSummary.textContent = `On-device (${label}). No network calls.`;
      }
    } catch {}
  }
}

void init();
