import test from "node:test";
import assert from "node:assert/strict";

import { scanText, redactTextWithPlaceholders } from "../src/text/text-scanner.js";

test("scanText detects card (Luhn), AWS key, and email", () => {
  const input =
    "My card 4111 1111 1111 1111 was charged twice. Key: AKIAIOSFODNN7EXAMPLE. Mail: alice@example.com";
  const { detections } = scanText(input);
  const types = detections.map((d) => d.type);
  assert.ok(types.includes("CARD_NUMBER"));
  assert.ok(types.includes("AWS_KEY"));
  assert.ok(types.includes("EMAIL_ID"));
});

test("scanText rejects invalid Luhn card numbers", () => {
  const input = "Order ref 4111 1111 1111 1112 should not pass Luhn.";
  const { detections } = scanText(input);
  assert.equal(detections.filter((d) => d.type === "CARD_NUMBER").length, 0);
});

test("scanText respects disabled UI rules", () => {
  const input = "Card 4111 1111 1111 1111 and AKIAIOSFODNN7EXAMPLE";
  const { detections } = scanText(input, {
    id: true,
    credentials: false,
    contact: true,
    api: true,
  });
  const types = detections.map((d) => d.type);
  assert.ok(!types.includes("CARD_NUMBER"));
  assert.ok(types.includes("AWS_KEY"));
});

test("redactTextWithPlaceholders replaces right-to-left with indexed tags and merges NER", () => {
  const input = "Hi John Doe, card 4111 1111 1111 1111 and AKIAIOSFODNN7EXAMPLE";
  const nerDetections = [
    { type: "PERSON", start: 2, end: 11, confidence: 0.92, source: "ner" }, // includes leading space
    { type: "SWIFT_BIC", start: 41, end: 62, confidence: 0.99, source: "ner" }, // overlaps AWS_KEY
  ];
  const { detections } = scanText(input, { id: true, credentials: true, contact: true, api: true }, nerDetections);
  const { redactedText, findings } = redactTextWithPlaceholders(input, detections);
  assert.equal(redactedText, "Hi [NAME_1], card [CARD_1] and [AWS_KEY_1]");
  assert.equal(findings.length, 3);
});
