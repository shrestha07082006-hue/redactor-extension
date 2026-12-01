/**
 * Browser-safe Text PII Scanner & Redactor.
 * Wraps piidetector.js (Tier 0 regex + Luhn/Verhoeff/IBAN/IPv4 checksums),
 * adds standalone API/secret token patterns, maps findings to Redactor UI rules,
 * and merges optional offscreen Ettin NER detections without duplicating logic.
 */
import piidetector from "../vendor/piidetector.cjs";
const { detectPII } = piidetector;

const EXTRA_TOKEN_PATTERNS = {
  AWS_KEY: /\b(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b/g,
  GITHUB_TOKEN: /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{30,}\b/g,
  JWT_TOKEN: /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g,
  BEARER_TOKEN: /(?<=\bAuthorization\s*:\s*Bearer\s+)[A-Za-z0-9._~+/=-]{16,}/gi,
  SSN: /\b\d{3}-\d{2}-\d{4}\b/g,
};

const TYPE_TO_RULE = {
  // id: ID & documents
  AADHAAR: "id",
  PAN_NUMBER: "id",
  PASSPORT_NUMBER: "id",
  VOTER_ID: "id",
  DRIVING_LICENSE: "id",
  DATE_OF_BIRTH: "id",
  DOB: "id",
  AGE: "id",
  TAX_ID: "id",
  SSN: "id",
  NATIONAL_ID: "id",
  EMPLOYEE_ID: "id",
  STUDENT_ID: "id",
  PATIENT_ID: "id",
  POLICY_NUMBER: "id",
  CUSTOMER_ID: "id",
  UNIQUE_ID: "id",
  DATE: "id",
  CERTIFICATE_LICENSE_NUMBER: "id",
  MEDICAL_RECORD_NUMBER: "id",
  HEALTH_PLAN_BENEFICIARY_NUMBER: "id",

  // credentials: Credentials & cards
  CARD_NUMBER: "credentials",
  CREDIT_DEBIT_CARD: "credentials",
  BANK_ACCOUNT: "credentials",
  ACCOUNT_NUMBER: "credentials",
  BANK_ROUTING_NUMBER: "credentials",
  IBAN: "credentials",
  IFSC_CODE: "credentials",
  SWIFT_BIC: "credentials",
  GSTIN: "credentials",
  UPI_VPA: "credentials",
  USERNAME: "credentials",
  USER_NAME: "credentials",
  PASSWORD: "credentials",
  PIN: "credentials",
  OTP: "credentials",
  CVV: "credentials",

  // contact: Contact details & personal names/locations
  EMAIL_ID: "contact",
  EMAIL: "contact",
  PHONE_NUMBER: "contact",
  IP_ADDRESS: "contact",
  IPV4: "contact",
  IPV6: "contact",
  MAC_ADDRESS: "contact",
  DEVICE_ID: "contact",
  DEVICE_IDENTIFIER: "contact",
  FIRST_NAME: "contact",
  LAST_NAME: "contact",
  PERSON: "contact",
  NAME: "contact",
  FULL_NAME: "contact",
  STREET_ADDRESS: "contact",
  ADDRESS: "contact",
  CITY: "contact",
  STATE: "contact",
  COUNTY: "contact",
  COUNTRY: "contact",
  POSTCODE: "contact",
  COORDINATE: "contact",
  COMPANY_NAME: "contact",
  URL: "contact",

  // api: API keys & tokens
  API_KEY: "api",
  AWS_KEY: "api",
  GITHUB_TOKEN: "api",
  JWT_TOKEN: "api",
  BEARER_TOKEN: "api",
  HTTP_COOKIE: "api",
};

const TYPE_META = {
  CARD_NUMBER: { label: "Card number", method: "Luhn passed", tag: "CARD" },
  CREDIT_DEBIT_CARD: { label: "Card number", method: "NER entity", tag: "CARD" },
  AADHAAR: { label: "Aadhaar ID", method: "Verhoeff passed", tag: "AADHAAR" },
  PAN_NUMBER: { label: "PAN number", method: "Pattern match", tag: "PAN" },
  PASSPORT_NUMBER: { label: "Passport number", method: "Pattern match", tag: "PASSPORT" },
  VOTER_ID: { label: "Voter ID", method: "Pattern match", tag: "VOTER_ID" },
  DRIVING_LICENSE: { label: "Driving license", method: "Pattern match", tag: "DL" },
  SSN: { label: "SSN / ID", method: "Pattern match", tag: "ID" },
  DATE_OF_BIRTH: { label: "Date of birth", method: "Pattern match", tag: "DOB" },
  IBAN: { label: "IBAN", method: "Checksum passed", tag: "IBAN" },
  IFSC_CODE: { label: "IFSC code", method: "Pattern match", tag: "IFSC" },
  SWIFT_BIC: { label: "SWIFT / BIC", method: "Pattern match", tag: "SWIFT" },
  UPI_VPA: { label: "UPI handle", method: "Pattern match", tag: "UPI" },
  BANK_ACCOUNT: { label: "Bank account", method: "Label + pattern", tag: "ACCOUNT" },
  USERNAME: { label: "Username", method: "Label match", tag: "USER" },
  PASSWORD: { label: "Password", method: "Label match", tag: "PASSWORD" },
  PIN: { label: "PIN", method: "Label match", tag: "PIN" },
  OTP: { label: "OTP code", method: "Label match", tag: "OTP" },
  EMAIL_ID: { label: "Personal email", method: "Pattern match", tag: "EMAIL" },
  EMAIL: { label: "Personal email", method: "NER entity", tag: "EMAIL" },
  PHONE_NUMBER: { label: "Phone number", method: "Pattern + context", tag: "PHONE" },
  IP_ADDRESS: { label: "IP address", method: "IPv4 validated", tag: "IP" },
  MAC_ADDRESS: { label: "MAC address", method: "Pattern match", tag: "MAC" },
  FIRST_NAME: { label: "Person name", method: "Ettin NER", tag: "NAME" },
  LAST_NAME: { label: "Person name", method: "Ettin NER", tag: "NAME" },
  PERSON: { label: "Person name", method: "Ettin NER", tag: "NAME" },
  STREET_ADDRESS: { label: "Street address", method: "Ettin NER", tag: "ADDRESS" },
  API_KEY: { label: "API key", method: "Pattern match", tag: "API_KEY" },
  AWS_KEY: { label: "AWS access key", method: "Pattern match", tag: "AWS_KEY" },
  GITHUB_TOKEN: { label: "GitHub token", method: "Pattern match", tag: "TOKEN" },
  JWT_TOKEN: { label: "JWT token", method: "Pattern match", tag: "JWT" },
  BEARER_TOKEN: { label: "Bearer token", method: "Pattern match", tag: "TOKEN" },
};

export function ruleForDetectionType(type) {
  const key = String(type || "").toUpperCase();
  return TYPE_TO_RULE[key] || "contact";
}

export function describeDetectionType(type, source = "regex") {
  const key = String(type || "PII").toUpperCase();
  const meta = TYPE_META[key];
  if (meta) {
    return {
      label: meta.label,
      method: source === "ner" && meta.method === "Pattern match" ? "Ettin NER" : meta.method,
      tag: meta.tag,
    };
  }
  const readable = key.replace(/_/g, " ").toLowerCase();
  return {
    label: readable.charAt(0).toUpperCase() + readable.slice(1),
    method: source === "ner" ? "Ettin NER" : "Pattern match",
    tag: key,
  };
}

function detectExtraTokens(text) {
  const detections = [];
  for (const [type, regex] of Object.entries(EXTRA_TOKEN_PATTERNS)) {
    regex.lastIndex = 0;
    let m;
    while ((m = regex.exec(text)) !== null) {
      detections.push({
        type,
        start: m.index,
        end: m.index + m[0].length,
        confidence: 0.96,
        source: "regex",
      });
    }
  }
  return detections;
}

function resolveNonOverlapping(candidates) {
  // Deterministic regex/checksum detections take precedence over overlapping NER guesses
  // (e.g., AWS_KEY vs NER SWIFT_BIC), then longer span, then higher confidence.
  const sorted = [...candidates].sort((a, b) => {
    const aRegex = a.source === "regex" ? 1 : 0;
    const bRegex = b.source === "regex" ? 1 : 0;
    if (aRegex !== bRegex) return bRegex - aRegex;
    if (a.start !== b.start) return a.start - b.start;
    const lenDiff = (b.end - b.start) - (a.end - a.start);
    if (lenDiff !== 0) return lenDiff;
    return (b.confidence || 0) - (a.confidence || 0);
  });

  const selected = [];
  for (const det of sorted) {
    const overlaps = selected.some((ex) => det.start < ex.end && det.end > ex.start);
    if (!overlaps) selected.push(det);
  }
  return selected.sort((a, b) => a.start - b.start);
}

/**
 * Detects PII using piidetector.js + extra secret token regexes + optional NER detections,
 * filtered by enabled UI rules ({ id, credentials, contact, api }).
 */
export function scanText(text, enabledRules = { id: true, credentials: true, contact: true, api: true }, nerDetections = []) {
  const source = String(text ?? "");
  if (!source.trim()) return { text: source, detections: [] };

  const trimSpan = (start, end) => {
    let s = start;
    let e = end;
    while (s < e && /\s/.test(source[s])) s++;
    while (e > s && /\s/.test(source[e - 1])) e--;
    return [s, e];
  };

  const tier0 = detectPII(source).detections
    .map((d) => {
      const [start, end] = trimSpan(d.start, d.end);
      return {
        type: d.type,
        start,
        end,
        confidence: d.confidence,
        source: "regex",
      };
    })
    .filter((d) => d.end > d.start);

  const extras = detectExtraTokens(source);
  const ner = (nerDetections || [])
    .map((d) => {
      const [start, end] = trimSpan(d.start, d.end);
      return {
        type: String(d.type || "PII").toUpperCase(),
        start,
        end,
        confidence: Number(d.confidence ?? 0.5),
        source: "ner",
      };
    })
    .filter((d) => d.end > d.start);

  const merged = resolveNonOverlapping([...tier0, ...extras, ...ner]);
  const filtered = merged.filter((d) => enabledRules[ruleForDetectionType(d.type)] !== false);

  return { text: source, detections: filtered };
}

/**
 * Redacts detections right-to-left using indexed placeholders like [CARD_1], [AWS_KEY_1], [EMAIL_1].
 * Never mutates or logs raw PII values.
 */
export function redactTextWithPlaceholders(text, detections) {
  const source = String(text ?? "");
  const sortedAsc = [...(detections || [])].sort((a, b) => a.start - b.start);
  const tagCounts = new Map();

  const annotated = sortedAsc.map((det) => {
    const meta = describeDetectionType(det.type, det.source);
    const nextIdx = (tagCounts.get(meta.tag) || 0) + 1;
    tagCounts.set(meta.tag, nextIdx);
    const placeholder = `[${meta.tag}_${nextIdx}]`;
    return {
      ...det,
      label: meta.label,
      method: meta.method,
      placeholder,
    };
  });

  let redacted = source;
  for (let i = annotated.length - 1; i >= 0; i--) {
    const det = annotated[i];
    redacted = redacted.slice(0, det.start) + det.placeholder + redacted.slice(det.end);
  }

  return {
    redactedText: redacted,
    findings: annotated.map(({ type, start, end, confidence, source: src, label, method, placeholder }) => ({
      type,
      start,
      end,
      confidence,
      source: src,
      label,
      method,
      placeholder,
    })),
  };
}
