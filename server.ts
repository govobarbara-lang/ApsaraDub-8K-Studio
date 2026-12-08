import "dotenv/config";
import express from "express";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import { MsEdgeTTS, OUTPUT_FORMAT } from "msedge-tts";
import {
  decodeMediaBufferTo16kPcm,
  decodeMediaBufferToWavPreview,
  transcribeAudioKeyless,
  translateLinesKeylessBatch,
  translateLinesWithSmartContext,
  translateSingleKeyless,
  type SttLanguage,
  type SttModelMode,
  type SttTranslateTarget,
} from "./src/server/keylessStt.ts";
import {
  applySpeedAndPitchToWav,
  createCustomClonedVoice,
  deleteCustomVoice,
  getCustomVoiceById,
  getCustomVoicesDir,
  isValidCustomVoiceFilename,
  listCustomVoices,
  prepareCleanCloneSampleWav,
  resolveCustomVoicePath,
  transcodeWavToMp3,
  updateCustomVoiceMetadata,
} from "./src/server/keylessVoiceClone.ts";

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === "production";

const APSARA_GITHUB_RAW_BASE =
  "https://raw.githubusercontent.com/teyvote-cloud/ApsaraVox-Studio/main";
const VOXCPM_PRIMARY_URL =
  process.env.VOXCPM_BASE_URL?.replace(/\/+$/, "") ||
  "https://openbmb-voxcpm-demo.hf.space";
let voxCpmZeroGpuCooldownUntil = 0;
let voxCpmBusyCooldownUntil = 0;

function isZeroGpuQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /ZeroGPU|quota exceeded|runs limit/i.test(msg);
}

function isVoxCpmBusyError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /backend is busy|wait for your turn|SessionBusy|BackendBusy|concurrent generation/i.test(
    msg
  );
}

function getHfHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = process.env.HF_TOKEN?.trim();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

// Dedicated v1beta client for Gemini 3.8 TTS fallback
const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

interface GradioFileData {
  path: string;
  meta: { _type: "gradio.FileData" };
}

const uploadedRefCache = new Map<string, GradioFileData>();
const inFlightUploadCache = new Map<string, Promise<GradioFileData>>();
const inFlightAssetCache = new Map<string, Promise<string>>();

const preparedRefCache = new Map<string, string>();
const inFlightPrepRefCache = new Map<string, Promise<string>>();

class AdaptiveVoxCpmSemaphore {
  private maxConcurrent = 1;
  private active = 0;
  private waiters: Array<() => void> = [];
  private throttledUntil = 0;

  async run<T>(task: () => Promise<T>): Promise<T> {
    await this.acquire();
    try {
      return await task();
    } finally {
      this.release();
    }
  }

  reportBusy() {
    this.throttledUntil = Date.now() + 30000;
    this.maxConcurrent = 1;
  }

  reportSuccess() {
    // Keep concurrency at 1 on shared HF ZeroGPU space to prevent Character #2+ BackendBusy rejections
    if (Date.now() > this.throttledUntil && this.maxConcurrent < 1) {
      this.maxConcurrent = 1;
    }
  }

  private acquire(): Promise<void> {
    if (this.active < this.maxConcurrent) {
      this.active++;
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.waiters.push(() => {
        this.active++;
        resolve();
      });
    });
  }

  private release() {
    this.active = Math.max(0, this.active - 1);
    while (this.active < this.maxConcurrent && this.waiters.length > 0) {
      const next = this.waiters.shift();
      if (next) next();
    }
  }
}

const voxCpmSemaphore = new AdaptiveVoxCpmSemaphore();
let edgeWsCooldownUntil = 0;

const dubSynthCache = new Map<
  string,
  { audioBase64: string; durationSec: number; engineUsed: string }
>();
const MAX_DUB_CACHE_ITEMS = 250;
const activeTempDirs = new Set<string>();

function createManagedTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  activeTempDirs.add(dir);
  return dir;
}

function cleanupManagedTempDir(dir: string) {
  activeTempDirs.delete(dir);
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch {
    // ignore cleanup race
  }
}

function sweepStaleTempDirs(): number {
  let removed = 0;
  try {
    const tmpRoot = os.tmpdir();
    for (const entry of fs.readdirSync(tmpRoot)) {
      if (!entry.startsWith("apsaradub-")) continue;
      const fullPath = path.join(tmpRoot, entry);
      if (activeTempDirs.has(fullPath)) continue;
      try {
        fs.rmSync(fullPath, { recursive: true, force: true });
        removed++;
      } catch {
        // ignore locked files
      }
    }
  } catch {
    // ignore os.tmpdir read failure
  }
  return removed;
}

function setDubCache(
  key: string,
  val: { audioBase64: string; durationSec: number; engineUsed: string }
) {
  if (dubSynthCache.has(key)) dubSynthCache.delete(key);
  dubSynthCache.set(key, val);
  if (dubSynthCache.size > MAX_DUB_CACHE_ITEMS) {
    const oldestKey = dubSynthCache.keys().next().value;
    if (oldestKey) dubSynthCache.delete(oldestKey);
  }
}

const EMOTION_DIRECTIONS: Record<string, string> = {
  natural:
    "Speak in a relaxed, genuine everyday conversational Cambodian tone with warm human presence and soft audible breaths between phrases",
  happy_laugh:
    "Speak with genuine joy, bright audible smile, cheerful upbeat warmth, and natural light laughter",
  sad_tearful:
    "Speak with deep sadness and heartache, low tender trembling tone, heavy audible sighs, and slow fragile pauses",
  crying_sobbing:
    "Speak with a breaking, tear-filled voice as if actively crying with quivering pitch, choked breath catches, and heartfelt grief",
  angry_intense:
    "Speak with sharp, intense genuine anger and frustration, forceful delivery, sharp audible exhales, and urgent emphasis",
  surprised_gasp:
    "Speak with sudden genuine astonishment, quick audible gasp, lifted expressive pitch, and spontaneous breathless reaction",
  whisper_secret:
    "Speak in a close-mic, airy, breathy whisper with delicate consonants, gentle audible breathiness, and hushed intimacy",
  empathetic_comfort:
    "Speak with deep tenderness, gentle compassion, and soothing reassurance with soft warm breaths",
  singing_sweet:
    "Sing softly and melodiously in a sweet, gentle, lyrical singing voice with smooth flowing pitch melody and delicate sustained vowel vibrato",
};

const BREATH_DIRECTIONS: Record<string, string> = {
  subtle: "Include light subtle natural breathing between clauses",
  natural:
    "Include realistic audible human breathing, soft inhales before phrases, and lifelike conversational micro-pauses",
  expressive:
    "Make human breath sounds vivid and emotionally expressive with audible inhales, sighs, and airy vocal texture",
};

function sanitizeTextForSpeech(input: string): string {
  return input
    .replace(/<(?:breath|sigh|cry|sob)>/gi, " ... ")
    .replace(/<(?:laugh|gasp)>/gi, ", ")
    .replace(/\|[^|]+\|/g, " ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function buildAgeVoiceDirection(
  ageGroup?: string,
  ageYears?: number,
  gender?: string
): string | null {
  const isFemale = gender === "female";
  if (
    typeof ageYears === "number" &&
    Number.isFinite(ageYears) &&
    ageYears >= 5 &&
    ageYears <= 18
  ) {
    if (ageYears <= 11) {
      return isFemale
        ? `Young ${ageYears}-year-old Cambodian girl voice, bright light youthful pitch`
        : `Young ${ageYears}-year-old Cambodian boy voice, clear youthful schoolboy timbre`;
    }
    return `${ageYears}-year-old Cambodian ${isFemale ? "teenage girl" : "teenage boy"} voice, vibrant adolescent cadence`;
  }
  if (
    typeof ageYears === "number" &&
    Number.isFinite(ageYears) &&
    ageYears >= 60 &&
    ageYears <= 100
  ) {
    return isFemale
      ? `Authentic ${ageYears}-year-old Cambodian elder grandmother voice, gentle warm aged vocal texture`
      : `Authentic ${ageYears}-year-old Cambodian elder grandfather voice, dignified seasoned aged vocal grain`;
  }
  if (ageGroup === "child") {
    return "High bright Cambodian child voice ages 5-12, innocent playful tone";
  }
  if (ageGroup === "teen") {
    return "Fresh vibrant Cambodian teenager voice ages 13-18, natural youth timbre";
  }
  if (ageGroup === "senior") {
    return "Authentic elderly Cambodian elder voice ages 60-100, dignified aged grain and unhurried drama cadence";
  }
  if (ageGroup === "singer") {
    return "Melodious, gentle, sweet Cambodian singing voice with smooth flowing musical pitch contour";
  }
  return null;
}

function buildControlInstruction(params: {
  style?: string;
  persona?: string;
  emotion?: string;
  breathLevel?: string;
  ageGroup?: string;
  ageYears?: number;
  gender?: string;
}): string {
  const parts: string[] = [];
  const ageDir = buildAgeVoiceDirection(params.ageGroup, params.ageYears, params.gender);
  if (ageDir) parts.push(ageDir);
  if (params.emotion && EMOTION_DIRECTIONS[params.emotion]) {
    parts.push(EMOTION_DIRECTIONS[params.emotion]);
  }
  if (params.breathLevel && BREATH_DIRECTIONS[params.breathLevel]) {
    parts.push(BREATH_DIRECTIONS[params.breathLevel]);
  } else {
    parts.push(BREATH_DIRECTIONS.natural);
  }
  if (params.persona?.trim()) parts.push(params.persona.trim());
  if (params.style?.trim()) parts.push(params.style.trim());
  parts.push(
    "Authentic spoken Cambodian Khmer drama dubbing with expressive character acting and clear pronunciation"
  );
  return parts.join(". ");
}

function computeCfgValue(preset?: string, emotion?: string): number {
  const baseByPreset: Record<string, number> = {
    news_anchor: 2.0,
    storyteller: 1.85,
    short_reel: 1.95,
    teacher: 1.9,
    singing: 2.0,
  };
  const deltaByEmotion: Record<string, number> = {
    natural: 0,
    happy_laugh: 0.1,
    sad_tearful: -0.1,
    crying_sobbing: -0.15,
    angry_intense: 0.2,
    surprised_gasp: 0.15,
    whisper_secret: -0.2,
    empathetic_comfort: -0.05,
    singing_sweet: 0.15,
  };
  const base = baseByPreset[preset ?? ""] ?? 1.9;
  const delta = deltaByEmotion[emotion ?? ""] ?? 0;
  return Math.min(3.5, Math.max(1.2, Number((base + delta).toFixed(2))));
}

function getWavDurationSec(wavBuffer: Buffer): number {
  try {
    if (wavBuffer.length > 44 && wavBuffer.toString("ascii", 0, 4) === "RIFF") {
      const byteRate = wavBuffer.readUInt32LE(28);
      if (byteRate > 0) {
        let offset = 12;
        while (offset + 8 <= wavBuffer.length) {
          const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
          const chunkSize = wavBuffer.readUInt32LE(offset + 4);
          if (chunkId === "data") {
            return Number((chunkSize / byteRate).toFixed(3));
          }
          offset += 8 + chunkSize;
        }
        return Number(((wavBuffer.length - 44) / byteRate).toFixed(3));
      }
    }
  } catch {
    // fallback below
  }
  return 2.5;
}

function trimWavLeadingTrailingSilence(wavBuffer: Buffer): Buffer {
  try {
    if (wavBuffer.length <= 44 || wavBuffer.toString("ascii", 0, 4) !== "RIFF") {
      return wavBuffer;
    }
    let audioFormat = 1;
    let numChannels = 1;
    let sampleRate = 48000;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataSize = 0;

    let offset = 12;
    while (offset + 8 <= wavBuffer.length) {
      const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
      const chunkSize = wavBuffer.readUInt32LE(offset + 4);
      const payloadStart = offset + 8;
      if (chunkId === "fmt " && payloadStart + 16 <= wavBuffer.length) {
        audioFormat = wavBuffer.readUInt16LE(payloadStart);
        numChannels = wavBuffer.readUInt16LE(payloadStart + 2);
        sampleRate = wavBuffer.readUInt32LE(payloadStart + 4);
        bitsPerSample = wavBuffer.readUInt16LE(payloadStart + 14);
      } else if (chunkId === "data") {
        dataOffset = payloadStart;
        dataSize = Math.min(chunkSize, wavBuffer.length - payloadStart);
        break;
      }
      offset = payloadStart + chunkSize + (chunkSize % 2);
    }

    if (audioFormat !== 1 || bitsPerSample !== 16 || dataOffset < 0 || numChannels < 1) {
      return wavBuffer;
    }

    const frameBytes = numChannels * 2;
    const totalFrames = Math.floor(dataSize / frameBytes);
    const minFrames = Math.ceil(sampleRate * 0.25);
    if (totalFrames <= minFrames) return wavBuffer;

    const threshold = 260; // ~ -42 dBFS
    let firstFrame = -1;
    for (let f = 0; f < totalFrames; f++) {
      const base = dataOffset + f * frameBytes;
      let peak = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        const v = Math.abs(wavBuffer.readInt16LE(base + ch * 2));
        if (v > peak) peak = v;
      }
      if (peak >= threshold) {
        firstFrame = f;
        break;
      }
    }
    if (firstFrame === -1) return wavBuffer;

    let lastFrame = firstFrame;
    for (let f = totalFrames - 1; f >= firstFrame; f--) {
      const base = dataOffset + f * frameBytes;
      let peak = 0;
      for (let ch = 0; ch < numChannels; ch++) {
        const v = Math.abs(wavBuffer.readInt16LE(base + ch * 2));
        if (v > peak) peak = v;
      }
      if (peak >= threshold) {
        lastFrame = f;
        break;
      }
    }

    const startPad = Math.round(sampleRate * 0.015);
    const endPad = Math.round(sampleRate * 0.025);
    const trimStart = Math.max(0, firstFrame - startPad);
    const trimEnd = Math.min(totalFrames, lastFrame + 1 + endPad);
    const keptFrames = trimEnd - trimStart;
    if (keptFrames < minFrames || (trimStart === 0 && trimEnd === totalFrames)) {
      return wavBuffer;
    }

    const pcmBytes = keptFrames * frameBytes;
    const out = Buffer.allocUnsafe(44 + pcmBytes);
    out.write("RIFF", 0, "ascii");
    out.writeUInt32LE(36 + pcmBytes, 4);
    out.write("WAVE", 8, "ascii");
    out.write("fmt ", 12, "ascii");
    out.writeUInt32LE(16, 16);
    out.writeUInt16LE(1, 20);
    out.writeUInt16LE(numChannels, 22);
    out.writeUInt32LE(sampleRate, 24);
    out.writeUInt32LE(sampleRate * frameBytes, 28);
    out.writeUInt16LE(frameBytes, 32);
    out.writeUInt16LE(16, 34);
    out.write("data", 36, "ascii");
    out.writeUInt32LE(pcmBytes, 40);
    wavBuffer.copy(out, 44, dataOffset + trimStart * frameBytes, dataOffset + trimEnd * frameBytes);
    return out;
  } catch {
    return wavBuffer;
  }
}

async function ensureApsaraAssetCached(
  cacheDir: string,
  subFolder: "aistudio" | "samples",
  filename: string
): Promise<string> {
  const safeName = path.basename(filename.split("?")[0]);
  const targetDir = path.join(cacheDir, subFolder);
  fs.mkdirSync(targetDir, { recursive: true });
  const localPath = path.join(targetDir, safeName);

  if (fs.existsSync(localPath) && fs.statSync(localPath).size > 44) {
    return localPath;
  }

  const inflightKey = `${subFolder}::${safeName}`;
  const existing = inFlightAssetCache.get(inflightKey);
  if (existing) return existing;

  const job = (async () => {
    const remoteUrl = `${APSARA_GITHUB_RAW_BASE}/public/assets/${subFolder}/${encodeURIComponent(safeName)}`;
    const res = await fetch(remoteUrl, { signal: AbortSignal.timeout(20000) });
    if (!res.ok) {
      throw new Error(`Failed fetching ApsaraVox asset (${res.status}): ${safeName}`);
    }
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(localPath, buf);
    return localPath;
  })().finally(() => {
    inFlightAssetCache.delete(inflightKey);
  });

  inFlightAssetCache.set(inflightKey, job);
  return job;
}

async function readUpstreamJsonSafe<T = unknown>(
  res: Response,
  label: string
): Promise<T> {
  const ct = (res.headers.get("content-type") || "").toLowerCase();
  const text = await res.text();
  const trimmed = text.trimStart();
  if (trimmed.startsWith("<") || ct.includes("text/html")) {
    throw new Error(`${label} returned HTML instead of JSON (${res.status})`);
  }
  try {
    return (trimmed ? JSON.parse(text) : {}) as T;
  } catch {
    throw new Error(`${label} returned invalid JSON (${res.status})`);
  }
}

async function sendValidatedFileStream(
  res: express.Response,
  filePath: string,
  contentType: string,
  minBytes: number,
  disposition?: string
): Promise<void> {
  if (!fs.existsSync(filePath)) {
    throw new Error("Generated media output file is missing.");
  }
  const stat = fs.statSync(filePath);
  if (stat.size < minBytes) {
    throw new Error(`Generated media output is too small (${stat.size} bytes).`);
  }
  res.setHeader("Content-Type", contentType);
  res.setHeader("Content-Length", String(stat.size));
  res.setHeader("Cache-Control", "no-store");
  if (disposition) {
    res.setHeader("Content-Disposition", disposition);
  }
  await new Promise<void>((resolve, reject) => {
    const stream = fs.createReadStream(filePath);
    const cleanup = () => {
      stream.destroy();
    };
    res.once("close", cleanup);
    stream.on("error", (err) => {
      res.removeListener("close", cleanup);
      reject(err);
    });
    stream.on("end", () => {
      res.removeListener("close", cleanup);
      resolve();
    });
    stream.pipe(res);
  });
}

async function uploadAudioToGradioSpace(
  spaceUrl: string,
  absFilePath: string
): Promise<GradioFileData> {
  const cacheKey = `${spaceUrl}::${absFilePath}`;
  const cached = uploadedRefCache.get(cacheKey);
  if (cached) return cached;

  const inflight = inFlightUploadCache.get(cacheKey);
  if (inflight) return inflight;

  const job = (async () => {
    const bytes = fs.readFileSync(absFilePath);
    const ext = path.extname(absFilePath).toLowerCase();
    const mime = ext === ".mp3" ? "audio/mpeg" : "audio/wav";
    const form = new FormData();
    form.append("files", new Blob([bytes], { type: mime }), path.basename(absFilePath));

    const upRes = await fetch(`${spaceUrl}/gradio_api/upload`, {
      method: "POST",
      headers: getHfHeaders(),
      body: form,
      signal: AbortSignal.timeout(15000),
    });
    if (!upRes.ok) {
      throw new Error(`VoxCPM2 upload failed (${upRes.status})`);
    }
    const uploaded = await readUpstreamJsonSafe<string[]>(upRes, "VoxCPM2 upload");
    if (!Array.isArray(uploaded) || !uploaded[0]) {
      throw new Error("VoxCPM2 upload returned empty file reference.");
    }
    const fileData: GradioFileData = {
      path: uploaded[0],
      meta: { _type: "gradio.FileData" },
    };
    uploadedRefCache.set(cacheKey, fileData);
    return fileData;
  })().finally(() => {
    inFlightUploadCache.delete(cacheKey);
  });

  inFlightUploadCache.set(cacheKey, job);
  return job;
}

function parseGradioSseResult(sseText: string): { url?: string; path?: string } {
  const lines = sseText.split(/\r?\n/);
  let currentEvent = "";
  for (const line of lines) {
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const payload = line.slice(5).trim();
      if (currentEvent === "error") {
        throw new Error(`VoxCPM2 synthesis error: ${payload}`);
      }
      if (currentEvent === "complete") {
        let parsed: unknown;
        try {
          parsed = JSON.parse(payload);
        } catch {
          throw new Error("VoxCPM2 stream returned malformed JSON payload.");
        }
        const first = Array.isArray(parsed) ? parsed[0] : parsed;
        if (first && (first.url || first.path)) {
          return { url: first.url, path: first.path };
        }
      }
    }
  }
  throw new Error("VoxCPM2 stream ended without audio output.");
}

async function readGradioSseResultFast(
  sseRes: Response
): Promise<{ url?: string; path?: string }> {
  if (!sseRes.body || typeof sseRes.body.getReader !== "function") {
    return parseGradioSseResult(await sseRes.text());
  }
  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: false });
  let buffer = "";
  let currentEvent = "";

  const processLine = (rawLine: string): { url?: string; path?: string } | null => {
    const line = rawLine.trimEnd();
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const payload = line.slice(5).trim();
      if (currentEvent === "error") {
        throw new Error(`VoxCPM2 synthesis error: ${payload}`);
      }
      if (currentEvent === "complete") {
        let parsed: unknown;
        try {
          parsed = JSON.parse(payload);
        } catch {
          throw new Error("VoxCPM2 stream returned malformed JSON payload.");
        }
        const first = Array.isArray(parsed) ? parsed[0] : parsed;
        if (first && (first.url || first.path)) {
          return { url: first.url, path: first.path };
        }
      }
    }
    return null;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        buffer += decoder.decode(value, { stream: true });
        let nl = buffer.indexOf("\n");
        while (nl !== -1) {
          const line = buffer.slice(0, nl);
          buffer = buffer.slice(nl + 1);
          const found = processLine(line);
          if (found) {
            void reader.cancel().catch(() => {});
            return found;
          }
          nl = buffer.indexOf("\n");
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const line of buffer.split(/\r?\n/)) {
        const found = processLine(line);
        if (found) return found;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore
    }
  }
  throw new Error("VoxCPM2 stream ended without audio output.");
}

function is16BitMonoPcmWav(buf: Buffer): boolean {
  try {
    if (buf.length <= 44) return false;
    if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
      return false;
    }
    let offset = 12;
    while (offset + 8 <= buf.length) {
      const chunkId = buf.toString("ascii", offset, offset + 4);
      const chunkSize = buf.readUInt32LE(offset + 4);
      const payloadStart = offset + 8;
      if (chunkId === "fmt " && payloadStart + 16 <= buf.length) {
        const audioFormat = buf.readUInt16LE(payloadStart);
        const numChannels = buf.readUInt16LE(payloadStart + 2);
        const bitsPerSample = buf.readUInt16LE(payloadStart + 14);
        return audioFormat === 1 && numChannels === 1 && bitsPerSample === 16;
      }
      offset = payloadStart + chunkSize + (chunkSize % 2);
    }
  } catch {
    return false;
  }
  return false;
}

async function convertAudioBufferTo48kWav(
  inputBuffer: Buffer,
  extHint: string
): Promise<Buffer> {
  if (extHint === ".wav" && is16BitMonoPcmWav(inputBuffer)) {
    return inputBuffer;
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-"));
  const inPath = path.join(tmpDir, `in${extHint}`);
  const outPath = path.join(tmpDir, "out.wav");
  try {
    fs.writeFileSync(inPath, inputBuffer);
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", inPath, "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", outPath],
      { timeout: 25000 }
    );
    return fs.readFileSync(outPath);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function isPromptTooLongError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /PromptTooLongError|Prompt too long|token budget|too long|exceeds.*budget|MAX_TARGET_TEXT_CHARS/i.test(
    msg
  );
}

function isVoxCpmRetryableError(err: unknown): boolean {
  if (isZeroGpuQuotaError(err)) return false;
  const msg = err instanceof Error ? err.message : String(err);
  return /busy|queue|try again|SessionBusy|BackendBusy|concurrent generation|502|503|504|timeout|ECONNRESET|404|not found|does not exist/i.test(
    msg
  );
}

function estimateTextTokensConservative(text: string): number {
  let total = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 128) total += 0.35;
    else if (code >= 0x1780 && code <= 0x17ff) total += 3.2; // Khmer ~2.98 + safety
    else total += 2.2;
  }
  return Math.ceil(total) + 2;
}

async function prepareVoxCpmRefWav(absPath: string): Promise<string> {
  const cached = preparedRefCache.get(absPath);
  if (cached && fs.existsSync(cached) && fs.statSync(cached).size > 44) {
    return cached;
  }
  const inflight = inFlightPrepRefCache.get(absPath);
  if (inflight) return inflight;

  const job = (async () => {
    const ext = path.extname(absPath);
    const base = path.basename(absPath, ext);
    const outDir = path.join(os.tmpdir(), "apsaradub-voxref-cache");
    fs.mkdirSync(outDir, { recursive: true });
    const outPath = path.join(outDir, `${base}_48k_clean.wav`);

    if (fs.existsSync(outPath) && fs.statSync(outPath).size > 44) {
      preparedRefCache.set(absPath, outPath);
      return outPath;
    }

    const tmpOut = `${outPath}.${Date.now()}.tmp.wav`;
    try {
      await execFileAsync(
        "ffmpeg",
        [
          "-y",
          "-i",
          absPath,
          "-vn",
          "-t",
          "9.5",
          "-af",
          "highpass=f=75,silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,loudnorm=I=-16:TP=-1.5:LRA=11",
          "-ar",
          "48000",
          "-ac",
          "1",
          "-c:a",
          "pcm_s16le",
          tmpOut,
        ],
        { timeout: 25000 }
      );
      if (fs.existsSync(tmpOut) && fs.statSync(tmpOut).size > 44) {
        fs.renameSync(tmpOut, outPath);
        preparedRefCache.set(absPath, outPath);
        return outPath;
      }
    } catch {
      try {
        if (fs.existsSync(tmpOut)) fs.unlinkSync(tmpOut);
      } catch {
        // ignore
      }
    }
    return absPath;
  })().finally(() => {
    inFlightPrepRefCache.delete(absPath);
  });

  inFlightPrepRefCache.set(absPath, job);
  return job;
}

function getWavPeakAmplitude(wavBuffer: Buffer): number {
  try {
    if (wavBuffer.length <= 44 || wavBuffer.toString("ascii", 0, 4) !== "RIFF") {
      return 1;
    }
    let dataOffset = 44;
    let dataSize = wavBuffer.length - 44;
    let offset = 12;
    while (offset + 8 <= wavBuffer.length) {
      const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
      const chunkSize = wavBuffer.readUInt32LE(offset + 4);
      if (chunkId === "data") {
        dataOffset = offset + 8;
        dataSize = Math.min(chunkSize, wavBuffer.length - dataOffset);
        break;
      }
      offset += 8 + chunkSize + (chunkSize % 2);
    }
    let peak = 0;
    const end = dataOffset + dataSize;
    for (let i = dataOffset; i + 1 < end; i += 8) {
      const s = Math.abs(wavBuffer.readInt16LE(i));
      if (s > peak) peak = s;
    }
    return peak / 32768;
  } catch {
    return 1;
  }
}

function validateVoxCpmOutputQuality(
  wavBuffer: Buffer,
  targetText: string
): { ok: boolean; reason?: string } {
  const trimmed = trimWavLeadingTrailingSilence(wavBuffer);
  const dur = getWavDurationSec(trimmed);
  const peak = getWavPeakAmplitude(trimmed);
  const compactChars = targetText.replace(/[\s.,!?។ៗ៖"'"“”()\[\]-]+/g, "").length;

  if (peak < 0.008) {
    return { ok: false, reason: `VoxCPM2 audio is nearly silent (peak=${peak.toFixed(4)})` };
  }
  if (compactChars >= 16 && dur < 0.9) {
    return { ok: false, reason: `VoxCPM2 audio truncated (${dur.toFixed(2)}s for ${compactChars} chars)` };
  }
  const maxExpectedSec = Math.max(11.5, compactChars * 0.24 + 4.0);
  if (dur > maxExpectedSec) {
    return {
      ok: false,
      reason: `VoxCPM2 audio hallucinated/looped (${dur.toFixed(2)}s > ${maxExpectedSec.toFixed(1)}s max)`,
    };
  }
  return { ok: true };
}

/**
 * Deterministically normalize any 16-bit PCM WAV clip to consistent active-speech loudness
 * regardless of clip length (fixes short-clip single-pass loudnorm failures where clips stay at -31 LUFS).
 * Uses 20ms active-speech window gating + transparent soft-knee brickwall limiter at maxPeakDb.
 */
function levelPcmWavActiveSpeech(
  wavBuffer: Buffer,
  targetRmsDb = -16.0,
  maxPeakDb = -1.5
): Buffer {
  try {
    if (wavBuffer.length <= 44 || wavBuffer.toString("ascii", 0, 4) !== "RIFF") {
      return wavBuffer;
    }
    let audioFormat = 1;
    let numChannels = 1;
    let sampleRate = 48000;
    let bitsPerSample = 16;
    let dataOffset = -1;
    let dataSize = 0;

    let offset = 12;
    while (offset + 8 <= wavBuffer.length) {
      const chunkId = wavBuffer.toString("ascii", offset, offset + 4);
      const chunkSize = wavBuffer.readUInt32LE(offset + 4);
      const payloadStart = offset + 8;
      if (chunkId === "fmt " && payloadStart + 16 <= wavBuffer.length) {
        audioFormat = wavBuffer.readUInt16LE(payloadStart);
        numChannels = wavBuffer.readUInt16LE(payloadStart + 2);
        sampleRate = wavBuffer.readUInt32LE(payloadStart + 4);
        bitsPerSample = wavBuffer.readUInt16LE(payloadStart + 14);
      } else if (chunkId === "data") {
        dataOffset = payloadStart;
        dataSize = Math.min(chunkSize, wavBuffer.length - payloadStart);
        break;
      }
      offset = payloadStart + chunkSize + (chunkSize % 2);
    }

    if (audioFormat !== 1 || bitsPerSample !== 16 || dataOffset < 0 || numChannels < 1) {
      return wavBuffer;
    }

    const frameBytes = numChannels * 2;
    const totalFrames = Math.floor(dataSize / frameBytes);
    if (totalFrames < 64) return wavBuffer;

    const winFrames = Math.max(160, Math.round(sampleRate * 0.02));
    const windowMeanSq: number[] = [];
    let peakWindowRms = 0;

    for (let start = 0; start < totalFrames; start += winFrames) {
      const end = Math.min(totalFrames, start + winFrames);
      const count = (end - start) * numChannels;
      let sumSq = 0;
      for (let f = start; f < end; f++) {
        const base = dataOffset + f * frameBytes;
        for (let ch = 0; ch < numChannels; ch++) {
          const s = wavBuffer.readInt16LE(base + ch * 2) / 32768;
          sumSq += s * s;
        }
      }
      const meanSq = sumSq / Math.max(1, count);
      const rms = Math.sqrt(meanSq);
      windowMeanSq.push(meanSq);
      if (rms > peakWindowRms) peakWindowRms = rms;
    }

    if (peakWindowRms < 0.002) return wavBuffer;

    // Gate out pauses/breaths: keep windows within ~18.5 dB of peak speech energy
    const activeThreshSq = Math.pow(Math.max(0.006, peakWindowRms * 0.12), 2);
    let activeSumSq = 0;
    let activeCount = 0;
    for (const ms of windowMeanSq) {
      if (ms >= activeThreshSq) {
        activeSumSq += ms;
        activeCount++;
      }
    }
    if (activeCount === 0) return wavBuffer;

    const activeRms = Math.sqrt(activeSumSq / activeCount);
    if (activeRms < 0.001) return wavBuffer;

    const targetRms = Math.pow(10, targetRmsDb / 20);
    const ceiling = Math.pow(10, maxPeakDb / 20);
    const kneeStart = ceiling * 0.72;
    const rawGain = targetRms / activeRms;
    const gain = Math.min(20.0, Math.max(0.18, rawGain));

    if (Math.abs(gain - 1.0) < 0.03) {
      return wavBuffer;
    }

    const out = Buffer.from(wavBuffer);
    const softRoom = Math.max(0.01, ceiling - kneeStart);
    for (let f = 0; f < totalFrames; f++) {
      const base = dataOffset + f * frameBytes;
      for (let ch = 0; ch < numChannels; ch++) {
        const pos = base + ch * 2;
        const x = (out.readInt16LE(pos) / 32768) * gain;
        const ax = Math.abs(x);
        let limited = x;
        if (ax > kneeStart) {
          const over = (ax - kneeStart) / softRoom;
          limited = Math.sign(x) * (kneeStart + softRoom * Math.tanh(over));
        }
        const clamped = Math.max(-0.999, Math.min(0.999, limited));
        out.writeInt16LE(Math.round(clamped * 32767), pos);
      }
    }
    return out;
  } catch {
    return wavBuffer;
  }
}

async function normalizeDubOutputWav(wavBuffer: Buffer, volAdjust = 1.0): Promise<Buffer> {
  const preTrimmed = trimWavLeadingTrailingSilence(wavBuffer);
  const tmpDir = createManagedTempDir("apsaradub-norm-");
  const inPath = path.join(tmpDir, "in.wav");
  const outPath = path.join(tmpDir, "out.wav");
  try {
    fs.writeFileSync(inPath, preTrimmed);
    const filters = [
      "highpass=f=70",
      "acompressor=threshold=-22dB:ratio=3.0:attack=6:release=110:makeup=1",
    ];
    if (Math.abs(volAdjust - 1.0) > 0.03) {
      filters.push(`volume=${Math.max(0.75, Math.min(1.2, volAdjust)).toFixed(2)}`);
    }
    await execFileAsync(
      "ffmpeg",
      [
        "-y",
        "-i",
        inPath,
        "-af",
        filters.join(","),
        "-ar",
        "48000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        outPath,
      ],
      { timeout: 20000 }
    );
    const out = fs.readFileSync(outPath);
    const compressed = out.length > 44 ? out : preTrimmed;
    return levelPcmWavActiveSpeech(trimWavLeadingTrailingSilence(compressed), -16.0, -1.5);
  } catch {
    return levelPcmWavActiveSpeech(preTrimmed, -16.0, -1.5);
  } finally {
    cleanupManagedTempDir(tmpDir);
  }
}

async function callVoxCpm2Primary(params: {
  text: string;
  controlInstruction: string;
  refAbsPath: string;
  refText?: string;
  cfgValue: number;
}): Promise<Buffer> {
  return voxCpmSemaphore.run(async () => {
    const cleanRefPath = await prepareVoxCpmRefWav(params.refAbsPath);
    let fileData = await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, cleanRefPath);
    const promptText = params.refText?.trim() || "";
    const hasKhmer = /[\u1780-\u17FF]/.test(params.text) || /[\u1780-\u17FF]/.test(promptText);
    // For Khmer dialogue, Pure Zero-Shot Reference Cloning (use_prompt_text=false) prevents
    // prompt-text alignment cutoffs (0.34s) and looping hallucinations (20s+) on secondary characters.
    const estimatedUltimateTokens =
      estimateTextTokensConservative(promptText + params.text) + 240;
    let usePromptText = !hasKhmer && Boolean(promptText) && estimatedUltimateTokens <= 1850;
    const baseCfg = Math.min(2.2, Math.max(1.85, Number(params.cfgValue) || 2.0));

    const runPredict = async (
      refObj: GradioFileData,
      withPromptText: boolean,
      cfgVal: number,
      denoiseRef: boolean
    ) => {
      const effectivePrompt = withPromptText ? promptText : "";
      const effectiveControl = "";
      const callRes = await fetch(`${VOXCPM_PRIMARY_URL}/gradio_api/call/generate`, {
        method: "POST",
        headers: getHfHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          data: [
            params.text,
            effectiveControl,
            refObj,
            Boolean(withPromptText && effectivePrompt),
            effectivePrompt,
            cfgVal,
            false,
            denoiseRef,
          ],
        }),
        signal: AbortSignal.timeout(25000),
      });
      if (!callRes.ok) {
        throw new Error(`VoxCPM2 primary request failed (${callRes.status})`);
      }
      const { event_id } = await readUpstreamJsonSafe<{ event_id?: string }>(
        callRes,
        "VoxCPM2 primary"
      );
      if (!event_id) {
        throw new Error("VoxCPM2 primary missing event_id.");
      }
      const sseRes = await fetch(
        `${VOXCPM_PRIMARY_URL}/gradio_api/call/generate/${event_id}`,
        { headers: getHfHeaders(), signal: AbortSignal.timeout(65000) }
      );
      if (!sseRes.ok) {
        throw new Error(`VoxCPM2 stream failed (${sseRes.status})`);
      }
      return readGradioSseResultFast(sseRes);
    };

    const downloadAndConvert = async (resObj: { url?: string; path?: string }) => {
      const audioUrl =
        resObj.url ||
        (resObj.path ? `${VOXCPM_PRIMARY_URL}/gradio_api/file=${resObj.path}` : "");
      if (!audioUrl) {
        throw new Error("VoxCPM2 returned no audio URL.");
      }
      const audioRes = await fetch(audioUrl, { signal: AbortSignal.timeout(25000) });
      if (!audioRes.ok) {
        throw new Error(`Failed downloading VoxCPM2 audio (${audioRes.status})`);
      }
      const rawBuf = Buffer.from(await audioRes.arrayBuffer());
      if (rawBuf.length <= 44) {
        throw new Error("VoxCPM2 returned empty audio.");
      }
      const extHint = audioUrl.toLowerCase().includes(".mp3") ? ".mp3" : ".wav";
      return convertAudioBufferTo48kWav(rawBuf, extHint);
    };

    let lastErr: unknown;

    for (let attempt = 1; attempt <= 5; attempt++) {
      try {
        const useDenoise = attempt >= 2;
        const cfgForAttempt = attempt >= 2 ? 1.85 : baseCfg;
        const result = await runPredict(fileData, usePromptText, cfgForAttempt, useDenoise);
        const wavBuf = await downloadAndConvert(result);
        const check = validateVoxCpmOutputQuality(wavBuf, params.text);
        if (!check.ok) {
          usePromptText = false;
          if (attempt < 3) {
            lastErr = new Error(check.reason || "VoxCPM2 output quality check failed.");
            await new Promise((r) => setTimeout(r, 400));
            continue;
          }
          throw new Error(check.reason || "VoxCPM2 output quality check failed.");
        }
        voxCpmSemaphore.reportSuccess();
        return normalizeDubOutputWav(wavBuf);
      } catch (err) {
        lastErr = err;
        if (isZeroGpuQuotaError(err)) {
          voxCpmZeroGpuCooldownUntil = Date.now() + 10 * 60 * 1000;
          throw err;
        }
        if (usePromptText && isPromptTooLongError(err)) {
          usePromptText = false;
          continue;
        }
        if (attempt === 5 || !isVoxCpmRetryableError(err)) {
          if (isVoxCpmBusyError(err)) {
            voxCpmSemaphore.reportBusy();
            voxCpmBusyCooldownUntil = Date.now() + 12 * 1000;
          }
          throw err;
        }
        const errMsg = err instanceof Error ? err.message : String(err);
        if (isVoxCpmBusyError(err)) {
          voxCpmSemaphore.reportBusy();
        }
        if (/404|not found|does not exist|upload/i.test(errMsg)) {
          uploadedRefCache.delete(`${VOXCPM_PRIMARY_URL}::${cleanRefPath}`);
          fileData = await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, cleanRefPath);
        }
        const backoffMs = isVoxCpmBusyError(err)
          ? Math.min(6000, 1400 * attempt + Math.floor(Math.random() * 500))
          : Math.min(4000, 800 * attempt + Math.floor(Math.random() * 400));
        await new Promise((r) => setTimeout(r, backoffMs));
      }
    }

    throw lastErr || new Error("VoxCPM2 primary failed.");
  });
}

function isDailyQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /GenerateRequestsPerDay|PerDay|quotaValue":"10"|retryDelay":"[0-9]{4,}s/i.test(
    msg
  );
}

function isAuthKeyError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /API_KEY_INVALID|PERMISSION_DENIED|API key not valid|GEMINI_API_KEY is missing/i.test(
    msg
  );
}

function isTimeoutOrDeadlineError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /504|DEADLINE_EXCEEDED|Deadline expired|timeout|timed out|ETIMEDOUT/i.test(
    msg
  );
}

function isTransientError(err: unknown): boolean {
  if (isDailyQuotaError(err) || isAuthKeyError(err)) return false;
  const msg = err instanceof Error ? err.message : String(err);
  return /500|INTERNAL|503|UNAVAILABLE|high demand|429|RESOURCE_EXHAUSTED|502|504|DEADLINE_EXCEEDED|timeout|timed out|ETIMEDOUT|ECONNRESET|EPIPE|fetch failed|network|socket|UND_ERR|SyntaxError|JSON/i.test(
    msg
  );
}

function parseJsonArrayResilient<T = Record<string, unknown>>(rawText: string): T[] {
  let cleaned = (rawText || "[]").trim();
  if (cleaned.startsWith("```")) {
    cleaned = cleaned
      .replace(/^```(?:json)?\s*/i, "")
      .replace(/\s*```$/i, "")
      .trim();
  }
  if (!cleaned) return [];
  try {
    const parsed = JSON.parse(cleaned);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    const startIdx = cleaned.indexOf("[");
    if (startIdx >= 0) {
      const slice = cleaned.slice(startIdx);
      const lastCompleteObj = slice.lastIndexOf("}");
      if (lastCompleteObj > 0) {
        try {
          const recovered = JSON.parse(`${slice.slice(0, lastCompleteObj + 1)}]`);
          if (Array.isArray(recovered)) return recovered;
        } catch {
          // fall through to throw below
        }
      }
    }
    throw new SyntaxError("Invalid JSON array returned by AI model.");
  }
}

function isQuotaOrUnavailableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /429|RESOURCE_EXHAUSTED|quota|503|UNAVAILABLE|ZeroGPU|timeout|not configured/i.test(
    msg
  );
}

function parseFriendlyApiError(err: unknown): {
  statusCode: number;
  message: string;
} {
  const raw = err instanceof Error ? err.message : String(err);
  let code = 500;
  let innerMsg = raw;

  try {
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      const parsed = JSON.parse(jsonMatch[0]);
      if (typeof parsed?.error === "string") {
        innerMsg = parsed.error;
      } else {
        if (parsed?.error?.code) code = Number(parsed.error.code) || 500;
        if (parsed?.error?.message) innerMsg = String(parsed.error.message);
      }
    }
  } catch {
    // ignore JSON parse issues
  }

  if (isZeroGpuQuotaError(err)) {
    return {
      statusCode: 429,
      message:
        "កូតាឥតគិតថ្លៃរបស់ VoxCPM2 ZeroGPU អស់បណ្តោះអាសន្ន — សូមជ្រើសម៉ាស៊ីន ApsaraVox 47 (Auto) ឬ Neural ខ្មែរ។",
    };
  }
  if (isVoxCpmBusyError(err)) {
    return {
      statusCode: 503,
      message:
        "ម៉ាស៊ីនសំឡេង VoxCPM2 កំពុងជាប់រវល់ (Queue Busy) — សូមរង់ចាំបន្តិច ហើយសាកល្បងម្តងទៀត ឬជ្រើសម៉ាស៊ីន ApsaraVox 47 / Neural ខ្មែរ។",
    };
  }
  if (code === 503 || /503|UNAVAILABLE|high demand/i.test(raw)) {
    return {
      statusCode: 503,
      message:
        "ម៉ាស៊ីន AI កំពុងមានអ្នកប្រើប្រាស់ច្រើនបណ្តោះអាសន្ន (503 High Demand) — សូមរង់ចាំបន្តិច ហើយចុចព្យាយាមម្តងទៀត។",
    };
  }
  if (code === 504 || isTimeoutOrDeadlineError(err)) {
    return {
      statusCode: 504,
      message:
        "ម៉ាស៊ីន AI ចំណាយពេលលើសកំណត់ (504 Deadline Exceeded) — សូមព្យាយាមម្តងទៀត ឬបន្ថយទំហំវីដេអូ។",
    };
  }
  if (code === 429 || /429|RESOURCE_EXHAUSTED/i.test(raw)) {
    return {
      statusCode: 429,
      message:
        "សំណើទៅកាន់ម៉ាស៊ីន AI លើសកម្រិតកំណត់បណ្តោះអាសន្ន (429) — សូមរង់ចាំបន្តិច ហើយព្យាយាមម្តងទៀត។",
    };
  }
  if (code === 403 || (code === 400 && /API_KEY_INVALID|PERMISSION_DENIED/i.test(raw))) {
    return {
      statusCode: code,
      message:
        "សូមពិនិត្យ GEMINI_API_KEY របស់អ្នកក្នុងផ្ទាំង Settings > Secrets។",
    };
  }
  return { statusCode: code >= 400 && code < 600 ? code : 500, message: innerMsg };
}

async function callWithRetry<T>(
  fn: () => Promise<T>,
  maxAttempts = 3,
  baseDelayMs = 900,
  skipRetryOnTimeout = false
): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      if (
        isDailyQuotaError(err) ||
        isAuthKeyError(err) ||
        (skipRetryOnTimeout && isTimeoutOrDeadlineError(err)) ||
        !isTransientError(err) ||
        attempt === maxAttempts
      ) {
        throw err;
      }
      const jitter = Math.floor(Math.random() * 450);
      const waitMs = baseDelayMs * Math.pow(2, attempt - 1) + jitter;
      await new Promise((r) => setTimeout(r, waitMs));
    }
  }
  throw lastErr;
}


function hashVoiceOffset(voiceName: string): number {
  let h = 0;
  for (let i = 0; i < voiceName.length; i++) {
    h = (h * 31 + voiceName.charCodeAt(i)) | 0;
  }
  const slot = (Math.abs(h) % 7) - 3; // -3..+3
  return slot * 0.015; // +/- 4.5% subtle speaker individuality
}

function createSilent48kWav(durationSec = 0.45): Buffer {
  const sampleRate = 48000;
  const numSamples = Math.max(4800, Math.round(sampleRate * durationSec));
  const pcmBytes = numSamples * 2;
  const out = Buffer.alloc(44 + pcmBytes);
  out.write("RIFF", 0, "ascii");
  out.writeUInt32LE(36 + pcmBytes, 4);
  out.write("WAVE", 8, "ascii");
  out.write("fmt ", 12, "ascii");
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(1, 22);
  out.writeUInt32LE(sampleRate, 24);
  out.writeUInt32LE(sampleRate * 2, 28);
  out.writeUInt16LE(2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36, "ascii");
  out.writeUInt32LE(pcmBytes, 40);
  return out;
}

function escapeXmlForSsml(input: string): string {
  return input
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F]/g, " ")
    .replace(/&/g, " និង ")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;")
    .replace(/\s+/g, " ")
    .trim();
}

async function quickTranslateChineseCueToKhmer(chineseText: string): Promise<string> {
  if (!process.env.GEMINI_API_KEY) {
    return translateSingleKeyless(chineseText, "zh", "km");
  }
  for (const model of ["gemini-3.1-flash-lite", "gemini-4-hydrogen"] as const) {
    try {
      const res = await ai.models.generateContent({
        model,
        contents: chineseText,
        config: {
          httpOptions: { timeout: 15000 },
          systemInstruction:
            "Translate this single Chinese drama dialogue line into concise natural spoken Cambodian Khmer only. Return only the Khmer translation.",
          thinkingConfig: {
            thinkingLevel:
              model === "gemini-3.1-flash-lite"
                ? ThinkingLevel.MINIMAL
                : ThinkingLevel.LOW,
          },
        },
      });
      const out = (res.text || "").trim();
      if (out) return out;
    } catch {
      // try backup model
    }
  }
  return translateSingleKeyless(chineseText, "zh", "km");
}

async function applyTtsPitchAndToneFilters(params: {
  inputBuffer: Buffer;
  extHint: string;
  pitchFactor: number;
  ageGroup?: string;
  volAdjust: number;
}): Promise<Buffer> {
  const tmpDir = createManagedTempDir("apsaradub-edge-");
  const inPath = path.join(tmpDir, `in${params.extHint}`);
  const outPath = path.join(tmpDir, "out.wav");
  try {
    fs.writeFileSync(inPath, params.inputBuffer);
    const filters: string[] = ["highpass=f=70"];
    // Only apply asetrate pitch shift when explicitly requested (>2.5%), avoiding formant warping on Edge Neural TTS
    if (Math.abs(params.pitchFactor - 1) > 0.025) {
      const clampedFactor = Math.min(1.16, Math.max(0.88, params.pitchFactor));
      const shiftedRate = Math.round(48000 * clampedFactor);
      const tempoFix = Number((1 / clampedFactor).toFixed(4));
      filters.push(
        "aresample=48000",
        `asetrate=${shiftedRate}`,
        "aresample=48000",
        `atempo=${tempoFix}`
      );
    }
    filters.push("acompressor=threshold=-22dB:ratio=3.0:attack=6:release=110:makeup=1");

    await execFileAsync(
      "ffmpeg",
      [
        "-y",
        "-i",
        inPath,
        "-af",
        filters.join(","),
        "-ar",
        "48000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        outPath,
      ],
      { timeout: 20000 }
    );
    const out = fs.readFileSync(outPath);
    return levelPcmWavActiveSpeech(trimWavLeadingTrailingSilence(out), -16.0, -1.5);
  } finally {
    cleanupManagedTempDir(tmpDir);
  }
}

async function synthesizeWithGeminiTtsFallback(params: {
  text: string;
  gender: string;
  ageGroup?: string;
  emotion?: string;
  pitchFactor: number;
  volAdjust: number;
}): Promise<Buffer> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error("GEMINI_API_KEY is missing for TTS fallback.");
  }
  const isMale = params.gender === "male";
  const geminiVoice = isMale ? "Charon" : "Kore";
  const styleParts = [
    "Speak naturally in authentic Cambodian Khmer drama dubbing voice",
  ];
  if (params.emotion && EMOTION_DIRECTIONS[params.emotion]) {
    styleParts.push(EMOTION_DIRECTIONS[params.emotion]);
  }
  const res = await ttsAi.models.generateContent({
    model: "gemini-3.8-flash-lite-tts",
    contents: [
      {
        role: "user",
        parts: [
          {
            text: params.text,
            speechMetadata: { style: styleParts.join(". ") },
          },
        ],
      },
    ],
    config: {
      httpOptions: { timeout: 30000 },
      responseModalities: ["AUDIO"],
      speechConfig: {
        voiceConfig: {
          prebuiltVoiceConfig: { voiceName: geminiVoice },
        },
      },
    },
  });
  const base64Audio =
    res.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
  if (!base64Audio) {
    throw new Error("Gemini TTS fallback returned empty audio.");
  }
  const wavBuf = Buffer.from(base64Audio, "base64");
  return applyTtsPitchAndToneFilters({
    inputBuffer: wavBuf,
    extHint: ".wav",
    pitchFactor: params.pitchFactor,
    ageGroup: params.ageGroup,
    volAdjust: params.volAdjust,
  });
}

async function synthesizeWithEdgeKhmerTts(params: {
  text: string;
  gender: string;
  ageGroup?: string;
  voiceName: string;
  emotion?: string;
  targetPitchHz?: number;
}): Promise<Buffer> {
  const isMale = params.gender === "male";
  let rawText = params.text.trim();

  // If untranslated CJK text reaches Khmer Neural TTS, translate to Khmer first unless explicitly keeping CJK
  const hasKhmer = /[\u1780-\u17FF\u17E0-\u17E9]/.test(rawText);
  const hasLatin = /[A-Za-z]/.test(rawText);
  const hasKhmerOrLatin = hasKhmer || hasLatin || /[0-9]/.test(rawText);
  const hasCjk = /[\u4E00-\u9FFF]/.test(rawText);
  if (!hasKhmerOrLatin && hasCjk) {
    rawText = await quickTranslateChineseCueToKhmer(rawText);
  }

  // If line contains only punctuation / pauses (e.g. "..." or "។"), return clean silence instead of failing batch
  if (!/[\p{L}\p{N}]/u.test(rawText)) {
    return createSilent48kWav(0.45);
  }

  const ssmlSafeText = escapeXmlForSsml(rawText);
  if (!ssmlSafeText) {
    return createSilent48kWav(0.45);
  }

  const afterHasKhmer = /[\u1780-\u17FF\u17E0-\u17E9]/.test(rawText);
  const afterHasCjk = /[\u4E00-\u9FFF]/.test(rawText);
  const afterHasLatin = /[A-Za-z]/.test(rawText);

  const voiceId =
    !afterHasKhmer && afterHasCjk
      ? isMale
        ? "zh-CN-YunxiNeural"
        : "zh-CN-XiaoxiaoNeural"
      : !afterHasKhmer && afterHasLatin
      ? isMale
        ? "en-US-GuyNeural"
        : "en-US-JennyNeural"
      : isMale
      ? "km-KH-PisethNeural"
      : "km-KH-SreymomNeural";

  // Express character/age pitch individuality via clean native Neural SSML prosody
  // (avoiding formant-distorting FFmpeg asetrate / muffling lowpass on secondary characters)
  let pitchPct = Math.round(hashVoiceOffset(params.voiceName || "Sota") * 100); // -4.5%..+4.5%
  let ratePct = 0;
  let fallbackPitchFactor = 1.0 + hashVoiceOffset(params.voiceName || "Sota");

  if (typeof params.targetPitchHz === "number" && params.targetPitchHz > 60) {
    const baseline = isMale ? 124 : 202;
    const ratio = params.targetPitchHz / baseline;
    fallbackPitchFactor = Math.max(0.88, Math.min(1.16, ratio));
    pitchPct = Math.max(-14, Math.min(14, Math.round((ratio - 1) * 85)));
  }

  if (params.ageGroup === "child") {
    pitchPct = 14;
    ratePct = 3;
    fallbackPitchFactor = isMale ? 1.14 : 1.12;
  } else if (params.ageGroup === "teen") {
    pitchPct = 6;
    ratePct = 2;
    fallbackPitchFactor = isMale ? 1.06 : 1.05;
  } else if (params.ageGroup === "senior") {
    pitchPct = -8;
    ratePct = -5;
    fallbackPitchFactor = isMale ? 0.92 : 0.94;
  }

  const volAdjust = 1.0;
  if (params.emotion === "happy_laugh") {
    ratePct += 5;
    pitchPct += 3;
  } else if (params.emotion === "sad_tearful" || params.emotion === "crying_sobbing") {
    ratePct -= 8;
    pitchPct -= 3;
  } else if (params.emotion === "angry_intense") {
    ratePct += 7;
    pitchPct += 2;
  } else if (params.emotion === "surprised_gasp") {
    ratePct += 8;
    pitchPct += 6;
  } else if (params.emotion === "whisper_secret") {
    ratePct -= 5;
  } else if (params.emotion === "empathetic_comfort") {
    ratePct -= 4;
  }

  const clampedPitch = Math.max(-20, Math.min(20, Math.round(pitchPct)));
  const clampedRate = Math.max(-25, Math.min(25, Math.round(ratePct)));
  const fmtPct = (v: number) => `${v >= 0 ? "+" : ""}${v}%`;

  let mp3Buf: Buffer | null = null;
  let lastEdgeErr: unknown;

  const canTryEdgeWs =
    Date.now() >= edgeWsCooldownUntil || !process.env.GEMINI_API_KEY;

  if (canTryEdgeWs) {
    for (let edgeAttempt = 0; edgeAttempt < 2 && !mp3Buf; edgeAttempt++) {
      if (edgeAttempt > 0) {
        await new Promise((r) => setTimeout(r, 180));
      }
      const tts = new MsEdgeTTS({ connectionTimeoutMs: 4500, synthesisTimeoutMs: 8500 });
      try {
        await tts.setMetadata(voiceId, OUTPUT_FORMAT.AUDIO_24KHZ_96KBITRATE_MONO_MP3);
        const { audioStream } = tts.toStream(ssmlSafeText, {
          pitch: fmtPct(clampedPitch),
          rate: fmtPct(clampedRate),
        });

        const chunks: Buffer[] = [];
        for await (const chunk of audioStream) {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
        }
        const combined = Buffer.concat(chunks);
        if (combined.length >= 128) {
          mp3Buf = combined;
          lastEdgeErr = undefined;
        } else {
          lastEdgeErr = new Error("Edge Neural Khmer TTS returned empty audio.");
        }
      } catch (err) {
        lastEdgeErr = err;
        if (edgeAttempt === 1) {
          edgeWsCooldownUntil = Date.now() + 2 * 60 * 1000;
        }
      } finally {
        try {
          tts.close();
        } catch {
          // ignore close errors
        }
      }
    }
  }

  if (!mp3Buf) {
    // Immediate fallback to Gemini 3.8 Flash Lite TTS without wasting retry delays
    if (process.env.GEMINI_API_KEY) {
      try {
        return await synthesizeWithGeminiTtsFallback({
          text: rawText,
          gender: params.gender,
          ageGroup: params.ageGroup,
          emotion: params.emotion,
          pitchFactor: fallbackPitchFactor,
          volAdjust,
        });
      } catch {
        // throw original Edge error below if fallback also fails
      }
    }
    throw lastEdgeErr || new Error("Edge Neural Khmer TTS returned empty audio.");
  }

  return applyTtsPitchAndToneFilters({
    inputBuffer: mp3Buf,
    extHint: ".mp3",
    pitchFactor: 1.0,
    ageGroup: params.ageGroup,
    volAdjust,
  });
}

function getDramaGenrePrompt(genre: string): string {
  switch (genre) {
    case "palace":
      return "Chinese historical palace/wuxia drama (រឿងភាគបុរាណចិន/រាជវាំង). Use authentic Khmer royal/historical court drama diction where appropriate (e.g., ព្រះអង្គ, ម្ចាស់ក្សត្រី, ទូលបង្គំ, មេទ័ព, លោកគ្រូ) while staying crisp, emotional, and natural for voice dubbing.";
    case "wuxia":
      return "Chinese martial arts wuxia/xianxia drama (រឿងគុននិយម/ទេពអប្សរ). Use poetic yet punchy Khmer martial drama phrasing (e.g., លោកគ្រូ, សិស្សប្អូន, ពិភពគុន, ក្បាច់គុន).";
    case "modern":
      return "Modern Chinese urban/romance drama (រឿងភាគសម័យទំនើប). Use natural, relatable contemporary Cambodian spoken Khmer (e.g., បង, អូន, ឯង, លោកប្រធាន, ហេតុអ្វី, មែនឬអត់).";
    default:
      return "Expressive Cambodian Khmer drama dubbing style matching speaker emotion and lip-sync length.";
  }
}

async function createApp() {
  sweepStaleTempDirs();
  const app = express();
  app.use(express.json({ limit: "35mb" }));

  const cacheDir = path.resolve(__dirname, "public", "assets", "cache");
  fs.mkdirSync(cacheDir, { recursive: true });

  // Clean temporary dub synthesis buffers and any stale FFmpeg temp folders after video download
  app.post("/api/system/cleanup-temp", (_req, res) => {
    const clearedCacheEntries = dubSynthCache.size;
    dubSynthCache.clear();
    const removedTempDirs = sweepStaleTempDirs();
    res.json({
      cleared: true,
      clearedCacheEntries,
      removedTempDirs,
    });
  });

  // Serve & proxy ApsaraVox-Studio GitHub audio assets with local disk cache
  app.get("/assets/aistudio/:filename", async (req, res) => {
    try {
      const localPath = await ensureApsaraAssetCached(
        cacheDir,
        "aistudio",
        req.params.filename
      );
      res.sendFile(localPath);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : "Asset not found",
      });
    }
  });

  app.get("/assets/samples/:filename", async (req, res) => {
    try {
      const localPath = await ensureApsaraAssetCached(
        cacheDir,
        "samples",
        req.params.filename
      );
      res.sendFile(localPath);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : "Sample not found",
      });
    }
  });

  // Sync live manifest metadata from https://github.com/teyvote-cloud/ApsaraVox-Studio
  app.get("/api/apsara/manifest", async (_req, res) => {
    try {
      const [manifestRes, presetsRes] = await Promise.all([
        fetch(
          `${APSARA_GITHUB_RAW_BASE}/public/assets/aistudio/voices-manifest_0c1e0dff.json`,
          { signal: AbortSignal.timeout(10000) }
        ),
        fetch(
          `${APSARA_GITHUB_RAW_BASE}/public/assets/aistudio/voice_presets_d9d76a60.json`,
          { signal: AbortSignal.timeout(10000) }
        ),
      ]);
      if (!manifestRes.ok || !presetsRes.ok) {
        throw new Error("Unable to reach ApsaraVox-Studio GitHub repository.");
      }
      const voicesManifest = await readUpstreamJsonSafe<{ voices?: unknown[] }>(
        manifestRes,
        "ApsaraVox manifest"
      );
      const voicePresets = await readUpstreamJsonSafe(
        presetsRes,
        "ApsaraVox presets"
      );
      res.json({
        synced: true,
        repo: "https://github.com/teyvote-cloud/ApsaraVox-Studio.git",
        voiceCount: Array.isArray(voicesManifest?.voices)
          ? voicesManifest.voices.length
          : 0,
        voicesManifest,
        voicePresets,
      });
    } catch (err) {
      res.status(502).json({
        synced: false,
        error: err instanceof Error ? err.message : "GitHub sync failed",
      });
    }
  });

  // Incremental O(N) JSON object extractor for streaming Gemini Type.ARRAY responses
  class JsonArrayStreamExtractor {
    private buffer = "";
    private scanIdx = 0;
    private inString = false;
    private escaped = false;
    private depth = 0;
    private objStart = -1;

    push(chunkText: string): Record<string, unknown>[] {
      if (!chunkText) return [];
      this.buffer += chunkText;
      const out: Record<string, unknown>[] = [];
      const len = this.buffer.length;
      while (this.scanIdx < len) {
        const ch = this.buffer[this.scanIdx];
        if (this.inString) {
          if (this.escaped) {
            this.escaped = false;
          } else if (ch === "\\") {
            this.escaped = true;
          } else if (ch === '"') {
            this.inString = false;
          }
        } else if (ch === '"') {
          this.inString = true;
        } else if (ch === "{") {
          if (this.depth === 0) this.objStart = this.scanIdx;
          this.depth++;
        } else if (ch === "}") {
          if (this.depth > 0) {
            this.depth--;
            if (this.depth === 0 && this.objStart >= 0) {
              const rawObj = this.buffer.slice(this.objStart, this.scanIdx + 1);
              this.objStart = -1;
              try {
                const parsed = JSON.parse(rawObj);
                if (parsed && typeof parsed === "object") {
                  out.push(parsed as Record<string, unknown>);
                }
              } catch {
                // ignore malformed partial object; final pass can recover if needed
              }
            }
          }
        }
        this.scanIdx++;
      }
      return out;
    }

    get fullText(): string {
      return this.buffer;
    }
  }

  const validAgeGroups = new Set(["child", "teen", "adult", "senior"]);

  const normalizeExtractedCue = (
    item: Record<string, unknown>,
    idx: number,
    clipDur: number,
    offsetSec: number
  ) => {
    const chineseText = String(item.zh ?? item.chineseText ?? "").trim();
    const khmerText = String(item.km ?? item.khmerText ?? "").trim();
    if (!chineseText && !khmerText) return null;

    const rawStart = Number(item.s ?? item.startSec);
    const rawEnd = Number(item.e ?? item.endSec);
    const start = Math.max(
      0,
      Math.min(clipDur - 0.4, Number.isFinite(rawStart) ? rawStart : idx * 2.5)
    );
    const end = Math.max(
      start + 0.45,
      Math.min(clipDur, Number.isFinite(rawEnd) ? rawEnd : start + 2.5)
    );

    const rawGender = String(item.g ?? item.speakerGender ?? "").trim().toLowerCase();
    const speakerGender =
      rawGender === "m" || rawGender === "male" ? "male" : "female";

    const rawAge = String(item.a ?? item.speakerAgeGroup ?? "").trim().toLowerCase();
    const speakerAgeGroup = (
      validAgeGroups.has(rawAge) ? rawAge : "adult"
    ) as "child" | "teen" | "adult" | "senior";

    const rawEmotion = String(item.m ?? item.emotion ?? "natural").trim();
    const emotion = EMOTION_DIRECTIONS[rawEmotion] ? rawEmotion : "natural";
    const speakerName = String(item.n ?? item.speakerName ?? "តួអង្គ ១").trim();

    return {
      startSec: Number((start + offsetSec).toFixed(2)),
      endSec: Number((end + offsetSec).toFixed(2)),
      speakerName: speakerName || "តួអង្គ ១",
      speakerGender,
      speakerAgeGroup,
      emotion,
      chineseText,
      khmerText,
    };
  };

  const compactSinglePassSchema = {
    type: Type.ARRAY,
    items: {
      type: Type.OBJECT,
      properties: {
        s: { type: Type.NUMBER, description: "startSec" },
        e: { type: Type.NUMBER, description: "endSec" },
        n: { type: Type.STRING, description: "Khmer speaker name" },
        g: { type: Type.STRING, description: "f or m" },
        a: { type: Type.STRING, description: "child|teen|adult|senior" },
        m: { type: Type.STRING, description: "emotion key" },
        zh: { type: Type.STRING, description: "original speech text" },
        km: { type: Type.STRING, description: "concise natural Khmer translation" },
      },
      required: ["s", "e", "n", "g", "a", "m", "zh", "km"],
    },
  };

  const buildTranscribePayload = (body: Record<string, unknown>) => {
    const {
      audioBase64,
      mimeType = "audio/wav",
      durationSec = 45,
      offsetSec = 0,
      dramaGenre = "palace",
      existingSpeakers = [],
      speedMode = "lightning",
    } = body ?? {};

    const clipDur = Math.max(0.5, Number(durationSec) || 45);
    const numOffset = Number(offsetSec) || 0;
    const genreGuide = getDramaGenrePrompt(String(dramaGenre || "palace"));
    const speakerHint =
      Array.isArray(existingSpeakers) && existingSpeakers.length > 0
        ? `Reuse Khmer names when same voice returns: ${existingSpeakers.join(", ")}.`
        : "Use consistent Khmer names (e.g. ព្រះនាង, មេទ័ព, តួស្រី ១, តួប្រុស ១, លោកតា, លោកយាយ, ក្មេងប្រុស, ក្មេងស្រី).";

    const audioContents = {
      parts: [
        {
          inlineData: {
            mimeType: String(mimeType || "audio/wav"),
            data: String(audioBase64),
          },
        },
        {
          text: `Clip ${clipDur.toFixed(2)}s. Group each speaker's continuous turn into 1 complete subtitle cue (split ONLY when speaker changes or pause > 1.2s, range 0..${clipDur.toFixed(2)}s) so sentences/words are never cut mid-turn. Return JSON array with keys s(startSec), e(endSec), n(Khmer speakerName), g("f"|"m"), a("child"|"teen"|"adult"|"senior"), m(emotion), zh(original speech), km(complete natural spoken Khmer dubbing). Return [] if silent/music only.`,
        },
      ],
    };

    const systemInstruction = `Lightning-fast drama audio splitter & Khmer dubbing translator.
${genreGuide}
${speakerHint}
Keys: s=startSec, e=endSec, n=Khmer speakerName, g="f"|"m", a="child"|"teen"|"adult"|"senior", m=natural|happy_laugh|sad_tearful|crying_sobbing|angry_intense|surprised_gasp|whisper_secret|empathetic_comfort, zh=original speech, km=pure spoken Khmer (no Chinese).`;

    const isAccurate = speedMode === "accurate";
    const primaryModel = isAccurate ? "gemini-4-hydrogen" : "gemini-3.1-flash-lite";
    const backupModel = isAccurate ? "gemini-3.1-flash-lite" : "gemini-4-hydrogen";

    return {
      clipDur,
      offsetSec: numOffset,
      audioContents,
      systemInstruction,
      primaryModel,
      backupModel,
    };
  };

  const runKeylessDramaChunk = async (
    body: Record<string, unknown>,
    signal?: AbortSignal,
    onCue?: (cue: NonNullable<ReturnType<typeof normalizeExtractedCue>>) => void
  ) => {
    const audioBase64 = String(body.audioBase64 || "");
    const mimeType = String(body.mimeType || "audio/wav");
    const extHint = mimeType.includes("mp3")
      ? ".mp3"
      : mimeType.includes("webm")
      ? ".webm"
      : mimeType.includes("mp4") || mimeType.includes("m4a")
      ? ".mp4"
      : ".wav";
    const rawBuf = Buffer.from(audioBase64, "base64");
    const clipDur = Math.max(0.5, Number(body.durationSec) || 45);
    const numOffset = Number(body.offsetSec) || 0;
    const speedMode = String(body.speedMode || "lightning");
    const dramaGenre = String(body.dramaGenre || "palace");
    const sourceLangRaw = String(body.sourceLanguage || "auto");
    const validLangs = new Set(["auto", "km", "zh", "en", "th", "vi", "ja", "ko"]);
    const sourceLang = (validLangs.has(sourceLangRaw) ? sourceLangRaw : "auto") as SttLanguage;
    const modelMode: SttModelMode =
      sourceLang === "km"
        ? "khmer"
        : speedMode === "fast"
        ? "fast"
        : speedMode === "accurate"
        ? "accurate"
        : "balanced";

    const decoded = await decodeMediaBufferTo16kPcm(rawBuf, extHint);
    const sttRes = await transcribeAudioKeyless({
      pcm: decoded.pcm,
      durationSec: decoded.durationSec || clipDur,
      offsetSec: numOffset,
      language: sourceLang,
      modelMode,
      diarize: true,
      dramaNaming: true,
      dramaGenre,
      translateTo: "km",
      preferGeminiAudio: true,
      waveformPeaks: decoded.waveformPeaks,
      peaksPerSec: decoded.peaksPerSec,
      signal,
      onSegment: (seg) => {
        if (!onCue) return;
        const cue = {
          startSec: seg.startSec,
          endSec: seg.endSec,
          speakerName: seg.speakerName,
          speakerGender: seg.speakerGender,
          speakerAgeGroup: seg.speakerAgeGroup,
          emotion: seg.emotion || "natural",
          chineseText: seg.text,
          khmerText: seg.translatedText || seg.text,
        };
        onCue(cue);
      },
    });

    const cues = sttRes.segments.map((seg) => ({
      startSec: seg.startSec,
      endSec: seg.endSec,
      speakerName: seg.speakerName,
      speakerGender: seg.speakerGender,
      speakerAgeGroup: seg.speakerAgeGroup,
      emotion: seg.emotion || "natural",
      chineseText: seg.text,
      khmerText: seg.translatedText || seg.text,
    }));

    return {
      cues,
      modelUsed: sttRes.modelUsed.includes("kiri")
        ? sttRes.modelUsed
        : `${sttRes.modelUsed} (kiri-stt)`,
      languageUsed: sttRes.languageUsed,
    };
  };

  // Lightning SSE Streaming Audio Listening -> Phrase Splitting -> Speaker Classification -> Khmer Translation
  app.post("/api/drama/transcribe-translate-stream", async (req, res) => {
    const abortCtrl = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) abortCtrl.abort();
    });

    try {
      const { audioBase64, useKeyless = true } = req.body ?? {};
      if (!audioBase64 || typeof audioBase64 !== "string") {
        return res.status(400).json({ error: "Audio data is required." });
      }

      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders?.();

      const writeSse = (event: string, data: unknown) => {
        if (res.writableEnded || abortCtrl.signal.aborted) return;
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };

      const shouldUseKeyless = useKeyless !== false || !process.env.GEMINI_API_KEY;
      if (shouldUseKeyless) {
        const keylessRes = await runKeylessDramaChunk(
          req.body ?? {},
          abortCtrl.signal,
          (cue) => writeSse("cue", cue)
        );
        writeSse("done", {
          count: keylessRes.cues.length,
          modelUsed: keylessRes.modelUsed,
          languageUsed: keylessRes.languageUsed,
        });
        if (!res.writableEnded) res.end();
        return;
      }

      const {
        clipDur,
        offsetSec,
        audioContents,
        systemInstruction,
        primaryModel,
        backupModel,
      } = buildTranscribePayload(req.body ?? {});

      const streamModel = async (modelName: string): Promise<number> => {
        const extractor = new JsonArrayStreamExtractor();
        let emittedCount = 0;

        const streamResp = await ai.models.generateContentStream({
          model: modelName,
          contents: audioContents,
          config: {
            httpOptions: { timeout: 60000 },
            abortSignal: abortCtrl.signal,
            systemInstruction,
            thinkingConfig: {
              thinkingLevel:
                modelName === "gemini-3.1-flash-lite"
                  ? ThinkingLevel.MINIMAL
                  : ThinkingLevel.LOW,
            },
            responseMimeType: "application/json",
            responseSchema: compactSinglePassSchema,
          },
        });

        for await (const chunk of streamResp) {
          if (abortCtrl.signal.aborted) break;
          const textPart = chunk.text ?? "";
          if (!textPart) continue;
          const items = extractor.push(textPart);
          for (const item of items) {
            const normalized = normalizeExtractedCue(item, emittedCount, clipDur, offsetSec);
            if (normalized) {
              emittedCount++;
              writeSse("cue", normalized);
            }
          }
        }

        // Recover any trailing objects if stream closed slightly before array bracket
        if (emittedCount === 0 && extractor.fullText.trim()) {
          const recovered = parseJsonArrayResilient<Record<string, unknown>>(
            extractor.fullText
          );
          for (const item of recovered) {
            const normalized = normalizeExtractedCue(item, emittedCount, clipDur, offsetSec);
            if (normalized) {
              emittedCount++;
              writeSse("cue", normalized);
            }
          }
        }

        return emittedCount;
      };

      let modelUsed = primaryModel;
      let count = 0;
      try {
        count = await streamModel(primaryModel);
      } catch (primaryErr) {
        if (abortCtrl.signal.aborted) throw primaryErr;
        if (isAuthKeyError(primaryErr) || isDailyQuotaError(primaryErr)) {
          const keylessRes = await runKeylessDramaChunk(
            req.body ?? {},
            abortCtrl.signal,
            (cue) => writeSse("cue", cue)
          );
          modelUsed = keylessRes.modelUsed;
          count = keylessRes.cues.length;
        } else {
          console.log(
            `Switching transcribe-translate-stream from ${primaryModel} to ${backupModel}`
          );
          modelUsed = backupModel;
          try {
            count = await streamModel(backupModel);
          } catch (backupErr) {
            if (abortCtrl.signal.aborted) throw backupErr;
            const keylessRes = await runKeylessDramaChunk(
              req.body ?? {},
              abortCtrl.signal,
              (cue) => writeSse("cue", cue)
            );
            modelUsed = keylessRes.modelUsed;
            count = keylessRes.cues.length;
          }
        }
      }

      writeSse("done", { count, modelUsed });
      if (!res.writableEnded) res.end();
    } catch (err) {
      if (abortCtrl.signal.aborted) {
        if (!res.writableEnded) res.end();
        return;
      }
      console.error("Transcribe-translate-stream error:", err);
      const formatted = parseFriendlyApiError(err);
      if (!res.headersSent) {
        res.status(formatted.statusCode).json({ error: formatted.message });
      } else if (!res.writableEnded) {
        res.write(
          `event: error\ndata: ${JSON.stringify({ error: formatted.message })}\n\n`
        );
        res.end();
      }
    }
  });

  // Ultra-fast Single-Pass Audio Listening -> Phrase Splitting -> Speaker Gender & Age Classification -> Khmer Translation
  app.post("/api/drama/transcribe-translate", async (req, res) => {
    try {
      const { audioBase64, useKeyless = true } = req.body ?? {};
      if (!audioBase64 || typeof audioBase64 !== "string") {
        return res.status(400).json({ error: "Audio data is required." });
      }

      if (useKeyless !== false || !process.env.GEMINI_API_KEY) {
        const keylessRes = await runKeylessDramaChunk(req.body ?? {});
        return res.json(keylessRes);
      }

      const {
        clipDur,
        offsetSec,
        audioContents,
        systemInstruction,
        primaryModel,
        backupModel,
      } = buildTranscribePayload(req.body ?? {});

      const runSinglePass = async (modelName: string) =>
        callWithRetry(
          async () => {
            const response = await ai.models.generateContent({
              model: modelName,
              contents: audioContents,
              config: {
                httpOptions: { timeout: 60000 },
                systemInstruction,
                thinkingConfig: {
                  thinkingLevel:
                    modelName === "gemini-3.1-flash-lite"
                      ? ThinkingLevel.MINIMAL
                      : ThinkingLevel.LOW,
                },
                responseMimeType: "application/json",
                responseSchema: compactSinglePassSchema,
              },
            });
            return parseJsonArrayResilient<Record<string, unknown>>(response.text ?? "[]");
          },
          2,
          400,
          true
        );

      let parsed: Record<string, unknown>[];
      let modelUsed = primaryModel;
      try {
        parsed = await runSinglePass(primaryModel);
      } catch (primaryErr) {
        if (isAuthKeyError(primaryErr) || isDailyQuotaError(primaryErr)) {
          const keylessRes = await runKeylessDramaChunk(req.body ?? {});
          return res.json(keylessRes);
        }
        console.log(`Switching transcribe-translate from ${primaryModel} to ${backupModel}`);
        try {
          parsed = await runSinglePass(backupModel);
          modelUsed = backupModel;
        } catch {
          const keylessRes = await runKeylessDramaChunk(req.body ?? {});
          return res.json(keylessRes);
        }
      }

      const cues = parsed
        .map((item, idx) => normalizeExtractedCue(item, idx, clipDur, offsetSec))
        .filter((c): c is NonNullable<typeof c> => Boolean(c));

      res.json({ cues, modelUsed });
    } catch (err) {
      console.error("Transcribe-translate error:", err);
      const formatted = parseFriendlyApiError(err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Batch or single-line Chinese -> Khmer translation (parallel sub-batched, with automatic keyless fallback)
  app.post("/api/drama/translate-lines", async (req, res) => {
    try {
      const {
        lines,
        dramaGenre = "palace",
        toneStyle = "natural",
        speedMode = "lightning",
        sourceLanguage = "auto",
        useKeyless = true,
      } = req.body ?? {};
      if (!Array.isArray(lines) || lines.length === 0) {
        return res.status(400).json({ error: "At least one dialogue line is required." });
      }

      const runKeylessLineTranslation = async () => {
        const smartRes = await translateLinesWithSmartContext({
          items: lines.map((l: { id?: string; chineseText?: string; text?: string; speakerName?: string; speakerGender?: string }) => ({
            id: String(l.id || ""),
            text: String(l.chineseText ?? l.text ?? ""),
            speakerName: l.speakerName ? String(l.speakerName) : undefined,
            speakerGender: l.speakerGender ? String(l.speakerGender) : undefined,
          })),
          sourceLang: String(sourceLanguage || "auto"),
          targetLang: "km",
          dramaGenre: String(dramaGenre || "palace"),
          preferGemini: Boolean(process.env.GEMINI_API_KEY),
        });
        const translations = lines.map(
          (l: {
            id?: string;
            speakerName?: string;
            speakerGender?: string;
            speakerAgeGroup?: string;
            emotion?: string;
            chineseText?: string;
          }) => {
            const tr = smartRes.translations.get(String(l.id || ""));
            const rawEmotion = tr?.emotion || String(l.emotion || "");
            return {
              id: String(l.id || ""),
              speakerName: String(l.speakerName || "តួអង្គ ១"),
              speakerGender: l.speakerGender === "male" ? "male" : "female",
              speakerAgeGroup: validAgeGroups.has(String(l.speakerAgeGroup || ""))
                ? String(l.speakerAgeGroup)
                : "adult",
              emotion: EMOTION_DIRECTIONS[rawEmotion] ? rawEmotion : "natural",
              khmerText: tr?.translatedText || String(l.chineseText || ""),
            };
          }
        );
        return { translations, modelUsed: smartRes.engineUsed };
      };

      if (useKeyless !== false || !process.env.GEMINI_API_KEY) {
        return res.json(await runKeylessLineTranslation());
      }

      const genreGuide = getDramaGenrePrompt(dramaGenre);
      const toneGuide =
        toneStyle === "concise"
          ? "Keep Khmer phrasing tight and punchy so it fits short dubbing durations effortlessly."
          : "Make the Khmer dialogue expressive, literary yet spoken-natural, and deeply dramatic.";

      const isAccurate = speedMode === "accurate";
      const primaryModel = isAccurate ? "gemini-4-hydrogen" : "gemini-3.1-flash-lite";
      const backupModel = isAccurate ? "gemini-3.1-flash-lite" : "gemini-4-hydrogen";

      const systemInstruction = `Elite Chinese-to-Khmer TV drama translation & dubbing adapter.
${genreGuide}
${toneGuide}
Preserve each "id", translate "chineseText" into fluent pure Khmer ("km"), infer/keep "n" (Khmer speakerName), "g" ("f"|"m"), "a" ("child"|"teen"|"adult"|"senior"), and "m" (natural|happy_laugh|sad_tearful|crying_sobbing|angry_intense|surprised_gasp|whisper_secret|empathetic_comfort).`;

      const responseSchema = {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            id: { type: Type.STRING },
            n: { type: Type.STRING },
            g: { type: Type.STRING },
            a: { type: Type.STRING },
            m: { type: Type.STRING },
            km: { type: Type.STRING },
          },
          required: ["id", "n", "g", "a", "m", "km"],
        },
      };

      const translateSlice = async (
        slice: Array<{ id: string; chineseText: string; speakerName?: string }>
      ) => {
        const payload = JSON.stringify(
          slice.map((l) => ({
            id: l.id,
            speakerName: l.speakerName || "",
            chineseText: l.chineseText,
          }))
        );
        const invoke = (modelName: string) =>
          callWithRetry(
            async () => {
              const response = await ai.models.generateContent({
                model: modelName,
                contents: payload,
                config: {
                  httpOptions: { timeout: 45000 },
                  systemInstruction,
                  thinkingConfig: {
                    thinkingLevel:
                      modelName === "gemini-3.1-flash-lite"
                        ? ThinkingLevel.MINIMAL
                        : ThinkingLevel.LOW,
                  },
                  responseMimeType: "application/json",
                  responseSchema,
                },
              });
              const rawRows = parseJsonArrayResilient<Record<string, unknown>>(
                response.text ?? "[]"
              );
              return rawRows.map((row) => {
                const rawG = String(row.g ?? row.speakerGender ?? "").trim().toLowerCase();
                const rawA = String(row.a ?? row.speakerAgeGroup ?? "").trim().toLowerCase();
                const rawM = String(row.m ?? row.emotion ?? "natural").trim();
                return {
                  id: String(row.id || ""),
                  speakerName: String(row.n ?? row.speakerName ?? "").trim(),
                  speakerGender: rawG === "m" || rawG === "male" ? "male" : "female",
                  speakerAgeGroup: validAgeGroups.has(rawA) ? rawA : "adult",
                  emotion: EMOTION_DIRECTIONS[rawM] ? rawM : "natural",
                  khmerText: String(row.km ?? row.khmerText ?? "").trim(),
                };
              });
            },
            2,
            400,
            true
          );

        try {
          return await invoke(primaryModel);
        } catch (err) {
          if (isAuthKeyError(err) || isDailyQuotaError(err)) {
            throw err;
          }
          return await invoke(backupModel);
        }
      };

      const BATCH_SIZE = 24;
      const slices: Array<Array<{ id: string; chineseText: string; speakerName?: string }>> = [];
      for (let i = 0; i < lines.length; i += BATCH_SIZE) {
        slices.push(lines.slice(i, i + BATCH_SIZE));
      }

      try {
        const results = new Array(slices.length);
        let cursor = 0;
        const workerCount = Math.min(8, slices.length);
        await Promise.all(
          Array.from({ length: workerCount }, async () => {
            while (true) {
              const idx = cursor++;
              if (idx >= slices.length) break;
              results[idx] = await translateSlice(slices[idx]);
            }
          })
        );

        res.json({ translations: results.flat(), modelUsed: primaryModel });
      } catch {
        res.json(await runKeylessLineTranslation());
      }
    } catch (err) {
      console.error("Translate-lines error:", err);
      const formatted = parseFriendlyApiError(err);
      res.status(formatted.statusCode).json({ error: formatted.message });
    }
  });

  // Pre-warm and upload character reference samples in parallel before batch synthesis
  app.post("/api/dub/warmup", async (req, res) => {
    try {
      const sampleUrls: string[] = Array.isArray(req.body?.sampleUrls)
        ? req.body.sampleUrls
        : [];
      const unique = Array.from(
        new Set(sampleUrls.filter((u): u is string => typeof u === "string" && u.length > 0))
      );

      await Promise.all(
        unique.map(async (sampleUrl) => {
          const cleanUrl = sampleUrl.split("?")[0];
          let localPath: string | undefined;
          if (cleanUrl.includes("/assets/custom-voices/")) {
            localPath = resolveCustomVoicePath(cleanUrl);
          } else if (cleanUrl.includes("/assets/samples/")) {
            localPath = await ensureApsaraAssetCached(cacheDir, "samples", path.basename(cleanUrl));
          } else if (cleanUrl.includes("/assets/aistudio/")) {
            localPath = await ensureApsaraAssetCached(cacheDir, "aistudio", path.basename(cleanUrl));
          }
          if (localPath) {
            const cleanPath = await prepareVoxCpmRefWav(localPath);
            await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, cleanPath);
          }
        })
      );
      res.json({ warmed: unique.length });
    } catch {
      res.json({ warmed: 0 });
    }
  });

  const resolveApsaraRefAudio = async (sampleUrl?: string): Promise<string | undefined> => {
    if (!sampleUrl || typeof sampleUrl !== "string") return undefined;
    const cleanUrl = sampleUrl.split("?")[0];
    if (cleanUrl.includes("/assets/custom-voices/")) {
      return resolveCustomVoicePath(cleanUrl);
    }
    if (cleanUrl.includes("/assets/samples/")) {
      return ensureApsaraAssetCached(cacheDir, "samples", path.basename(cleanUrl));
    }
    if (cleanUrl.includes("/assets/aistudio/")) {
      return ensureApsaraAssetCached(cacheDir, "aistudio", path.basename(cleanUrl));
    }
    return undefined;
  };

  interface SynthesizeCueInput {
    text?: string;
    voiceName?: string;
    sampleUrl?: string;
    refText?: string;
    gender?: string;
    ageGroup?: string;
    ageYears?: number;
    emotion?: string;
    breathLevel?: string;
    preset?: string;
    style?: string;
    persona?: string;
    engine?: string;
  }

  const synthesizeSingleCueOnServer = async (params: SynthesizeCueInput) => {
    const {
      text,
      voiceName = "Sota",
      sampleUrl = "",
      refText = "",
      gender = "female",
      ageGroup,
      ageYears,
      emotion = "natural",
      breathLevel = "natural",
      preset = "storyteller",
      style = "",
      persona = "",
      engine = "auto",
      targetPitchHz,
    } = params as SynthesizeCueInput & { targetPitchHz?: number };

    const cleanText = sanitizeTextForSpeech(String(text || ""));
    if (!cleanText) {
      throw new Error("Khmer text cannot be empty.");
    }

    const cacheKey = JSON.stringify([
      cleanText,
      voiceName,
      sampleUrl,
      gender,
      ageGroup || "",
      ageYears || "",
      emotion,
      breathLevel,
      preset,
      engine,
      targetPitchHz || "",
    ]);
    const cached = dubSynthCache.get(cacheKey);
    if (cached) {
      return {
        audioBase64: cached.audioBase64,
        mimeType: "audio/wav",
        durationSec: cached.durationSec,
        engineUsed: `${cached.engineUsed}-cached`,
        voiceName,
      };
    }

    const controlInstruction = buildControlInstruction({
      style,
      persona,
      emotion,
      breathLevel,
      ageGroup,
      ageYears,
      gender,
    });

    const cfgValue =
      engine === "voxcpm2" || engine === "auto" ? 2.0 : computeCfgValue(preset, emotion);

    let wavBuffer: Buffer | null = null;
    let engineUsed = "apsaravox-neural-km";
    let fallbackReason: string | undefined;

    const isVoxCoolingDown =
      Date.now() < voxCpmZeroGpuCooldownUntil || Date.now() < voxCpmBusyCooldownUntil;

    const shouldTryVoxCpm =
      engine === "voxcpm2" || (engine === "auto" && !isVoxCoolingDown);

    if (shouldTryVoxCpm) {
      if (engine === "voxcpm2" && Date.now() < voxCpmZeroGpuCooldownUntil) {
        const err = new Error(
          "កូតា ZeroGPU របស់ VoxCPM2 Clone សុទ្ធកំពុងសម្រាកបណ្តោះអាសន្ន — មិនប្តូរទៅសំឡេងចៃដន្យទេ។ សូមរង់ចាំបន្តិច ឬជ្រើស ApsaraVox 47 / Neural ខ្មែរ។"
        );
        (err as { statusCode?: number }).statusCode = 429;
        throw err;
      }

      try {
        const refAbsPath = await resolveApsaraRefAudio(sampleUrl);
        if (!refAbsPath) {
          throw new Error(
            `រកមិនឃើញឯកសារសំឡេងគំរូសម្រាប់តួអង្គ ${voiceName} ដើម្បី Clone ទេ។`
          );
        }

        wavBuffer = await callVoxCpm2Primary({
          text: cleanText,
          controlInstruction,
          refAbsPath,
          refText,
          cfgValue,
        });
        engineUsed = "apsaravox-voxcpm2";
      } catch (voxErr) {
        if (isZeroGpuQuotaError(voxErr)) {
          voxCpmZeroGpuCooldownUntil = Date.now() + 10 * 60 * 1000;
        } else if (isVoxCpmBusyError(voxErr)) {
          voxCpmBusyCooldownUntil = Date.now() + 12 * 1000;
        }
        if (engine === "voxcpm2") {
          throw voxErr;
        }
        fallbackReason = voxErr instanceof Error ? voxErr.message : String(voxErr);
      }
    } else if (engine !== "edge" && isVoxCoolingDown) {
      fallbackReason =
        Date.now() < voxCpmZeroGpuCooldownUntil
          ? "ZeroGPU quota cooldown active"
          : "VoxCPM2 queue busy cooldown active";
    }

    if (!wavBuffer) {
      if (engine === "voxcpm2") {
        const err = new Error(
          "ម៉ាស៊ីន VoxCPM2 Clone 48kHz សុទ្ធ មិនអាចតភ្ជាប់បានបណ្តោះអាសន្ន — ប្រព័ន្ធមិនប្តូរទៅសំឡេងផ្សេងដើម្បីរក្សាទឹកដមតួអង្គតែមួយ។"
        );
        (err as { statusCode?: number }).statusCode = 503;
        throw err;
      }
      wavBuffer = await synthesizeWithEdgeKhmerTts({
        text: cleanText,
        gender,
        ageGroup,
        voiceName,
        emotion,
        targetPitchHz: typeof targetPitchHz === "number" ? targetPitchHz : undefined,
      });
      engineUsed = "apsaravox-neural-km";
    }

    wavBuffer = trimWavLeadingTrailingSilence(wavBuffer);
    wavBuffer = levelPcmWavActiveSpeech(wavBuffer, -16.0, -1.5);
    const durationSec = getWavDurationSec(wavBuffer);
    const audioBase64 = wavBuffer.toString("base64");
    setDubCache(cacheKey, { audioBase64, durationSec, engineUsed });

    return {
      audioBase64,
      mimeType: "audio/wav",
      durationSec,
      engineUsed,
      voiceName,
      fallbackReason,
    };
  };

  // Lightning SSE Batch Synthesis: single request, deduped jobs, 5x-10x server workers, live streaming cues
  app.post("/api/dub/synthesize-batch-stream", async (req, res) => {
    let clientClosed = false;
    res.on("close", () => {
      if (!res.writableEnded) clientClosed = true;
    });

    try {
      const { jobs, engine = "auto" } = req.body ?? {};
      if (!Array.isArray(jobs) || jobs.length === 0) {
        return res.status(400).json({ error: "At least one synthesis job is required." });
      }

      res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders?.();

      const writeSse = (event: string, data: unknown) => {
        if (res.writableEnded || clientClosed) return;
        res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
      };

      // Non-blocking background pre-warm of unique voice samples so workers start immediately
      if (engine !== "edge") {
        const uniqueSampleUrls = Array.from(
          new Set(
            jobs
              .map((j: { sampleUrl?: unknown }) =>
                typeof j?.sampleUrl === "string" ? j.sampleUrl : ""
              )
              .filter(Boolean)
          )
        );
        void Promise.allSettled(
          uniqueSampleUrls.map(async (u) => {
            const localPath = await resolveApsaraRefAudio(u);
            if (localPath) {
              const cleanPath = await prepareVoxCpmRefWav(localPath);
              await uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, cleanPath);
            }
          })
        );
      }

      const dedupInflight = new Map<
        string,
        Promise<Awaited<ReturnType<typeof synthesizeSingleCueOnServer>>>
      >();
      let succeeded = 0;
      let clonedCount = 0;
      let nextIdx = 0;
      const concurrency =
        engine === "edge" ? Math.min(4, jobs.length) : Math.min(2, jobs.length);

      const worker = async () => {
        while (!clientClosed) {
          const idx = nextIdx++;
          if (idx >= jobs.length) break;
          const job = jobs[idx] as SynthesizeCueInput & { id?: string };
          const cueId = String(job?.id || `job_${idx}`);
          const jobEngine = String(job?.engine || engine || "auto");
          const sig = JSON.stringify([
            sanitizeTextForSpeech(String(job?.text || "")),
            job?.voiceName || "",
            job?.sampleUrl || "",
            job?.gender || "",
            job?.ageGroup || "",
            job?.ageYears || "",
            job?.emotion || "natural",
            job?.breathLevel || "natural",
            job?.preset || "storyteller",
            jobEngine,
          ]);

          try {
            let taskPromise = dedupInflight.get(sig);
            if (!taskPromise) {
              taskPromise = synthesizeSingleCueOnServer({
                ...job,
                engine: jobEngine,
              });
              dedupInflight.set(sig, taskPromise);
            }
            const result = await taskPromise;
            if (clientClosed) break;
            succeeded++;
            if (String(result.engineUsed || "").includes("voxcpm2")) {
              clonedCount++;
            }
            writeSse("cue", {
              id: cueId,
              ...result,
            });
          } catch (jobErr) {
            if (clientClosed) break;
            const formatted = parseFriendlyApiError(jobErr);
            writeSse("cue_error", {
              id: cueId,
              error: formatted.message,
            });
          }
        }
      };

      await Promise.all(Array.from({ length: concurrency }, () => worker()));
      writeSse("done", { succeeded, total: jobs.length, clonedCount });
      if (!res.writableEnded) res.end();
    } catch (err) {
      if (clientClosed) {
        if (!res.writableEnded) res.end();
        return;
      }
      console.error("Dub synthesize batch stream error:", err);
      const formatted = parseFriendlyApiError(err);
      if (!res.headersSent) {
        res.status(formatted.statusCode).json({ error: formatted.message });
      } else if (!res.writableEnded) {
        res.write(
          `event: error\ndata: ${JSON.stringify({ error: formatted.message })}\n\n`
        );
        res.end();
      }
    }
  });

  // Synthesize Khmer dubbing audio via ApsaraVox engines only (VoxCPM2 Clone + ApsaraVox Neural Khmer)
  app.post("/api/dub/synthesize", async (req, res) => {
    try {
      const cleanText = sanitizeTextForSpeech(String(req.body?.text || ""));
      if (!cleanText) {
        return res.status(400).json({ error: "Khmer text cannot be empty." });
      }
      const result = await synthesizeSingleCueOnServer(req.body ?? {});
      res.json(result);
    } catch (err) {
      const explicitCode = (err as { statusCode?: number })?.statusCode;
      const formatted = parseFriendlyApiError(err);
      const status = explicitCode || formatted.statusCode;
      if (status === 429 || status === 503 || status === 504) {
        console.warn("Dub synthesize notice:", formatted.message);
      } else {
        console.error("Dub synthesize error:", err);
      }
      res.status(status).json({ error: formatted.message });
    }
  });

  // Export timeline-aligned master 48kHz WAV dubbing track via ffmpeg
  app.post("/api/dub/export-wav", async (req, res) => {
    const tmpDir = createManagedTempDir("apsaradub-export-");
    try {
      const { segments, totalDurationSec = 30 } = req.body ?? {};
      if (!Array.isArray(segments) || segments.length === 0) {
        return res.status(400).json({ error: "No dubbed audio segments to export." });
      }

      const inputs: string[] = [
        "-f",
        "lavfi",
        "-t",
        String(Math.max(1, Number(totalDurationSec) || 30)),
        "-i",
        "anullsrc=r=48000:cl=mono",
      ];

      const filterParts: string[] = [];
      const mixLabels: string[] = ["[0:a]"];

      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        if (!seg?.audioBase64) continue;
        const segPath = path.join(tmpDir, `seg_${i}.wav`);
        fs.writeFileSync(segPath, Buffer.from(seg.audioBase64, "base64"));
        inputs.push("-i", segPath);

        const inputIdx = mixLabels.length;
        const delayMs = Math.max(0, Math.round((Number(seg.startSec) || 0) * 1000));
        const rate = Math.min(2.0, Math.max(0.5, Number(seg.playbackRate) || 1.0));
        const atempoFilter =
          Math.abs(rate - 1.0) > 0.02 ? `atempo=${rate.toFixed(3)},` : "";
        const label = `[a${inputIdx}]`;
        filterParts.push(
          `[${inputIdx}:a]aresample=48000,${atempoFilter}adelay=${delayMs}|${delayMs}${label}`
        );
        mixLabels.push(label);
      }

      req.body = undefined;

      if (mixLabels.length === 1) {
        return res.status(400).json({ error: "No valid audio segments provided." });
      }

      const outPath = path.join(tmpDir, "master_khmer_dub.wav");
      const filterComplex = `${filterParts.join(";")};${mixLabels.join("")}amix=inputs=${mixLabels.length}:duration=first:normalize=0[out]`;

      await execFileAsync(
        "ffmpeg",
        ["-y", ...inputs, "-filter_complex", filterComplex, "-map", "[out]", "-c:a", "pcm_s16le", outPath],
        { timeout: 45000 }
      );

      await sendValidatedFileStream(
        res,
        outPath,
        "audio/wav",
        44,
        'attachment; filename="apsaradub-khmer-master-48khz.wav"'
      );
    } catch (err) {
      console.error("WAV export error:", err);
      if (!res.headersSent) {
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed exporting master WAV track.",
        });
      }
    } finally {
      cleanupManagedTempDir(tmpDir);
    }
  });

  // Clean Vocal Removal: Strip spoken dialogue and keep background music (BGM) via FFmpeg Multi-Band DSP
  app.post(
    "/api/audio/remove-vocals",
    express.raw({ type: "application/octet-stream", limit: "200mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-bgm-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 128) {
          return res.status(400).json({ error: "សូមផ្ទុកឯកសារវីដេអូ ឬសំឡេងជាមុនសិន។" });
        }

        const modeParam = String(req.query.mode || "clean");
        const extParam = String(req.query.ext || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
        const safeExt = extParam.startsWith(".") ? extParam : `.${extParam}`;
        const inPath = path.join(tmpDir, `source${safeExt || ".mp4"}`);
        const outPath = path.join(tmpDir, "clean_bgm.wav");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        // Probe audio stream channels
        let channels = 2;
        try {
          const { stdout } = await execFileAsync(
            "ffprobe",
            [
              "-v",
              "error",
              "-select_streams",
              "a:0",
              "-show_entries",
              "stream=channels",
              "-of",
              "default=noprint_wrappers=1:nokey=1",
              inPath,
            ],
            { timeout: 15000 }
          );
          const parsedCh = parseInt(stdout.trim(), 10);
          if (Number.isFinite(parsedCh) && parsedCh > 0) channels = parsedCh;
        } catch {
          // fallback to assuming 2 channels
        }

        // Measure stereo side-channel energy (L-R) to avoid silence on pseudo-stereo mono sources
        let hasStereoSideEnergy = channels >= 2;
        if (channels >= 2) {
          try {
            const { stderr } = await execFileAsync(
              "ffmpeg",
              [
                "-v",
                "info",
                "-i",
                inPath,
                "-t",
                "12",
                "-af",
                "pan=mono|c0=0.5*c0-0.5*c1,astats=metadata=0:reset=0",
                "-f",
                "null",
                "-",
              ],
              { timeout: 20000 }
            );
            const rmsMatch = stderr.match(/RMS level dB:\s*([-\d.inf]+)/i);
            if (rmsMatch) {
              const val = rmsMatch[1].toLowerCase();
              if (val.includes("inf") || parseFloat(val) < -58) {
                hasStereoSideEnergy = false;
              }
            }
          } catch {
            // keep default
          }
        }

        let filterGraph = "";
        let strategy = "multiband-midside";

        if (!hasStereoSideEnergy) {
          strategy = "spectral-mono";
          // Mono / pseudo-stereo fallback: suppress spoken vocal formant bands (280Hz-3600Hz) while preserving warm bass & high strings
          filterGraph =
            modeParam === "deep"
              ? "asplit=2[low][high];[low]lowpass=f=200,volume=1.05[l];[high]highpass=f=200,bandreject=f=650:t=q:w=0.9,bandreject=f=1500:t=q:w=0.8,bandreject=f=2800:t=q:w=0.9,equalizer=f=4800:t=q:w=1.4:g=3.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-25,dynaudnorm=f=150:g=9"
              : "asplit=2[low][high];[low]lowpass=f=210,volume=1.02[l];[high]highpass=f=210,bandreject=f=1100:t=q:w=0.75,bandreject=f=2400:t=q:w=0.85,equalizer=f=420:t=q:w=1.2:g=-7,equalizer=f=4500:t=q:w=1.4:g=2.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-26,dynaudnorm=f=150:g=9";
        } else if (modeParam === "deep") {
          // Aggressive Dialogue Strip: tighter center suppression + vocal presence notch + bass preserved
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=145,volume=0.78[l];[high]highpass=f=145,stereotools=mode=lr>lr:mlev=0.015625:slev=1.35,bandreject=f=950:t=q:w=1.5,equalizer=f=2100:t=q:w=1.2:g=-6,equalizer=f=3400:t=q:w=1.4:g=-4[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-25,dynaudnorm=f=140:g=10";
        } else if (modeParam === "karaoke") {
          // Warm BGM + Drums & Strings preserved
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=210,volume=0.95[l];[high]highpass=f=210,stereotools=mode=lr>lr:mlev=0.045:slev=1.20[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-30,dynaudnorm=f=160:g=8";
        } else {
          // Clean Balanced Studio Vocal Removal
          filterGraph =
            "asplit=2[low][high];[low]lowpass=f=175,volume=0.88[l];[high]highpass=f=175,stereotools=mode=lr>lr:mlev=0.025:slev=1.25,equalizer=f=1150:t=q:w=1.1:g=-4,equalizer=f=2500:t=q:w=1.3:g=-3.5[h];[l][h]amix=inputs=2:normalize=0,afftdn=nf=-28,dynaudnorm=f=150:g=9";
        }

        await execFileAsync(
          "ffmpeg",
          [
            "-y",
            "-i",
            inPath,
            "-vn",
            "-af",
            filterGraph,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            outPath,
          ],
          { timeout: 90000 }
        );

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        res.setHeader("X-Vocal-Removal-Strategy", strategy);
        await sendValidatedFileStream(
          res,
          outPath,
          "audio/wav",
          44,
          'attachment; filename="apsaradub-clean-bgm-48khz.wav"'
        );
      } catch (err) {
        console.error("Vocal removal error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error:
              err instanceof Error
                ? `មិនអាចដកសំឡេងនិយាយចេញបាន៖ ${err.message}`
                : "Vocal removal failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Fallback WAV audio extraction when browser decodeAudioData fails on exotic containers (e.g. MKV/HEVC)
  app.post(
    "/api/audio/extract-wav",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-wav-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 128) {
          return res.status(400).json({ error: "Empty media payload." });
        }
        const inPath = path.join(tmpDir, "source.media");
        const outPath = path.join(tmpDir, "audio.wav");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        try {
          await execFileAsync(
            "ffmpeg",
            [
              "-y",
              "-i",
              inPath,
              "-vn",
              "-ar",
              "48000",
              "-ac",
              "2",
              "-c:a",
              "pcm_s16le",
              outPath,
            ],
            { timeout: 120000 }
          );
        } catch {
          return res.status(204).end();
        }

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        if (!fs.existsSync(outPath) || fs.statSync(outPath).size < 64) {
          return res.status(204).end();
        }

        await sendValidatedFileStream(res, outPath, "audio/wav", 64);
      } catch (err) {
        console.error("Extract WAV error:", err);
        if (!res.headersSent) {
          res.status(500).json({ error: "Audio extraction failed." });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Ultra-fast MP4 muxer for WebCodecs H.264 stream + 48kHz mixed WAV (zero re-encode at HD/FHD)
  // Body format: [4-byte uint32LE videoByteLength][video.mp4 bytes][audio.wav bytes]
  app.post(
    "/api/video/mux-fast",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-mux-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 16) {
          return res.status(400).json({ error: "Mux payload is invalid." });
        }

        const videoLen = rawBuf.readUInt32LE(0);
        if (videoLen < 64 || 4 + videoLen > rawBuf.length) {
          return res.status(400).json({ error: "Invalid video segment length." });
        }

        const videoSlice = rawBuf.subarray(4, 4 + videoLen);
        const audioSlice = rawBuf.subarray(4 + videoLen);

        const clampEven = (val: number) => {
          const clamped = Math.max(360, Math.min(7680, Math.round(val)));
          return clamped % 2 === 0 ? clamped : clamped + 1;
        };
        const targetW = clampEven(Number(req.query.w) || 1920);
        const targetH = clampEven(Number(req.query.h) || 1080);
        const canvasW = clampEven(Number(req.query.cw) || targetW);
        const canvasH = clampEven(Number(req.query.ch) || targetH);
        const tier = String(req.query.tier || "fhd").toLowerCase();
        const speed = String(req.query.speed || "turbo").toLowerCase() === "standard" ? "standard" : "turbo";
        const fps = Math.max(24, Math.min(60, Math.round(Number(req.query.fps) || 30)));

        const videoPath = path.join(tmpDir, "video.mp4");
        const audioPath = path.join(tmpDir, "audio.wav");
        const outPath = path.join(tmpDir, "export.mp4");
        fs.writeFileSync(videoPath, videoSlice);
        const hasAudio = audioSlice.length > 44;
        if (hasAudio) {
          fs.writeFileSync(audioPath, audioSlice);
        }
        req.body = undefined;

        const exactDimensions = canvasW === targetW && canvasH === targetH;
        const args: string[] = ["-y", "-i", videoPath];
        if (hasAudio) {
          args.push("-i", audioPath, "-map", "0:v:0", "-map", "1:a:0");
        } else {
          args.push("-map", "0:v:0");
        }

        if (exactDimensions) {
          // Stream copy video directly — takes ~0.2s without touching pixels
          args.push("-c:v", "copy");
        } else {
          const is8k = tier === "8k" || targetW >= 4320 || targetH >= 4320;
          const scaleFlag = speed === "turbo" ? "bilinear" : is8k ? "bicubic" : "lanczos";
          const vf =
            speed === "standard" && !is8k
              ? `scale=${targetW}:${targetH}:flags=${scaleFlag},unsharp=3:3:0.3:3:3:0.0`
              : `scale=${targetW}:${targetH}:flags=${scaleFlag}`;
          args.push(
            "-vf",
            vf,
            "-vsync",
            "cfr",
            "-r",
            String(fps),
            "-g",
            String(fps * 2),
            "-c:v",
            "libx264",
            "-preset",
            speed === "turbo" ? "ultrafast" : "veryfast",
            ...(speed === "turbo" ? ["-tune", "zerolatency"] : []),
            "-crf",
            speed === "turbo" ? "20" : "18",
            "-threads",
            "0",
            "-pix_fmt",
            "yuv420p"
          );
        }

        if (hasAudio) {
          args.push("-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest");
        }
        args.push("-movflags", "+faststart", outPath);

        await execFileAsync("ffmpeg", args, { timeout: 180000 });

        try {
          fs.rmSync(videoPath, { force: true });
          if (hasAudio) fs.rmSync(audioPath, { force: true });
        } catch {
          // ignore
        }

        await sendValidatedFileStream(
          res,
          outPath,
          "video/mp4",
          256,
          `attachment; filename="apsaradub-${tier}-${targetW}x${targetH}.mp4"`
        );
      } catch (err) {
        console.error("Fast MP4 mux error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error: err instanceof Error ? err.message : "Fast MP4 mux failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Transcode & upscale browser-rendered MediaRecorder fallback video to crisp MP4 (H.264 + AAC 48kHz)
  app.post(
    "/api/video/transcode",
    express.raw({ type: "application/octet-stream", limit: "400mb" }),
    async (req, res) => {
      const tmpDir = createManagedTempDir("apsaradub-mp4-");
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 256) {
          return res.status(400).json({ error: "Video payload is empty." });
        }

        const rawW = Number(req.query.w) || 1920;
        const rawH = Number(req.query.h) || 1080;
        const clampEven = (val: number) => {
          const clamped = Math.max(360, Math.min(7680, Math.round(val)));
          return clamped % 2 === 0 ? clamped : clamped + 1;
        };
        const targetW = clampEven(rawW);
        const targetH = clampEven(rawH);
        const tier = String(req.query.tier || "fhd").toLowerCase();
        const speed = String(req.query.speed || "turbo").toLowerCase() === "standard" ? "standard" : "turbo";
        const fps = Math.max(24, Math.min(60, Math.round(Number(req.query.fps) || 30)));
        const is8k = tier === "8k" || targetW >= 4320 || targetH >= 4320;
        const is4k = !is8k && (tier === "4k" || targetW >= 2160 || targetH >= 2160);
        const is2k = !is8k && !is4k && (tier === "2k" || targetW >= 1440 || targetH >= 1440);

        const inPath = path.join(tmpDir, "render.media");
        const outPath = path.join(tmpDir, "export.mp4");
        fs.writeFileSync(inPath, rawBuf);
        req.body = undefined;

        let srcW = 0;
        let srcH = 0;
        try {
          const { stdout } = await execFileAsync(
            "ffprobe",
            [
              "-v",
              "error",
              "-select_streams",
              "v:0",
              "-show_entries",
              "stream=width,height",
              "-of",
              "csv=p=0",
              inPath,
            ],
            { timeout: 10000 }
          );
          const parts = stdout.trim().split(",");
          srcW = Number(parts[0]) || 0;
          srcH = Number(parts[1]) || 0;
        } catch {
          // Proceed with transcode if ffprobe fails
        }

        const exactSize = srcW === targetW && srcH === targetH;
        const args: string[] = ["-y", "-i", inPath];

        if (!exactSize) {
          const scaleFlag =
            speed === "turbo" ? "bilinear" : is8k ? "bicubic" : "lanczos";
          const vf =
            speed === "standard" && (is2k || is4k)
              ? `scale=${targetW}:${targetH}:flags=${scaleFlag},unsharp=3:3:0.3:3:3:0.0`
              : `scale=${targetW}:${targetH}:flags=${scaleFlag}`;
          args.push("-vf", vf);
        }
        const preset =
          speed === "turbo"
            ? "ultrafast"
            : is8k || is4k
            ? "ultrafast"
            : "veryfast";
        const crf = speed === "turbo" || is8k ? "20" : "18";
        args.push(
          "-vsync",
          "cfr",
          "-r",
          String(fps),
          "-g",
          String(fps * 2),
          "-c:v",
          "libx264",
          "-preset",
          preset,
          ...(speed === "turbo" ? ["-tune", "zerolatency"] : []),
          "-crf",
          crf,
          "-threads",
          "0",
          "-pix_fmt",
          "yuv420p"
        );

        args.push(
          "-movflags",
          "+faststart",
          "-c:a",
          "aac",
          "-b:a",
          "192k",
          "-ar",
          "48000",
          outPath
        );

        await execFileAsync("ffmpeg", args, { timeout: 180000 });

        try {
          fs.rmSync(inPath, { force: true });
        } catch {
          // ignore
        }

        await sendValidatedFileStream(
          res,
          outPath,
          "video/mp4",
          256,
          `attachment; filename="apsaradub-${tier}-${targetW}x${targetH}.mp4"`
        );
      } catch (err) {
        console.error("Video MP4 transcode error:", err);
        if (!res.headersSent) {
          res.status(500).json({
            error: err instanceof Error ? err.message : "MP4 transcode failed.",
          });
        }
      } finally {
        cleanupManagedTempDir(tmpDir);
      }
    }
  );

  // Kiri-Style Keyless Speech-to-Text: Decode any audio/video for waveform & trimmer preview
  app.post(
    "/api/stt/analyze",
    express.raw({ type: "application/octet-stream", limit: "250mb" }),
    async (req, res) => {
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 64) {
          return res.status(400).json({ error: "Empty media payload." });
        }
        const ext = String(req.query.ext || ".mp4").replace(/[^a-zA-Z0-9.]/g, "");
        const decoded = await decodeMediaBufferToWavPreview(rawBuf, ext || ".mp4");
        req.body = undefined;
        res.json({
          durationSec: decoded.durationSec,
          waveformPeaks: decoded.waveformPeaks,
          peaksPerSec: decoded.peaksPerSec,
          wavBase64: decoded.wavBuffer.toString("base64"),
        });
      } catch (err) {
        console.error("STT analyze error:", err);
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed analyzing media audio.",
        });
      }
    }
  );

  // Kiri-Style Keyless Speech-to-Text Streaming (Zero API Key, Whisper ONNX + Acoustic Diarization)
  app.post(
    "/api/stt/transcribe-stream",
    express.raw({ type: "application/octet-stream", limit: "250mb" }),
    async (req, res) => {
      const abortCtrl = new AbortController();
      res.on("close", () => {
        if (!res.writableEnded) abortCtrl.abort();
      });

      try {
        let rawBuf: Buffer;
        let ext = ".wav";
        let language: SttLanguage = "auto";
        let modelMode: SttModelMode = "balanced";
        let trimStartSec: number | undefined;
        let trimEndSec: number | undefined;
        let diarize = true;
        let translateTo: SttTranslateTarget = "none";
        let maxWordsPerLine = 0;

        if (Buffer.isBuffer(req.body)) {
          rawBuf = req.body;
          ext = String(req.query.ext || ".mp4").replace(/[^a-zA-Z0-9.]/g, "") || ".mp4";
          language = (String(req.query.language || "auto") as SttLanguage) || "auto";
          modelMode = (String(req.query.modelMode || "balanced") as SttModelMode) || "balanced";
          const ts = Number(req.query.trimStartSec);
          const te = Number(req.query.trimEndSec);
          if (Number.isFinite(ts) && ts > 0) trimStartSec = ts;
          if (Number.isFinite(te) && te > 0) trimEndSec = te;
          diarize = String(req.query.diarize ?? "true") !== "false";
          translateTo = (String(req.query.translateTo || "none") as SttTranslateTarget) || "none";
          maxWordsPerLine = Math.max(0, Math.min(30, Number(req.query.maxWordsPerLine) || 0));
          req.body = undefined;
        } else {
          const body = (req.body ?? {}) as Record<string, unknown>;
          const b64 = String(body.audioBase64 || "");
          if (!b64) {
            return res.status(400).json({ error: "Audio payload is required." });
          }
          rawBuf = Buffer.from(b64, "base64");
          ext = String(body.ext || ".wav");
          language = (String(body.language || "auto") as SttLanguage) || "auto";
          modelMode = (String(body.modelMode || "balanced") as SttModelMode) || "balanced";
          if (typeof body.trimStartSec === "number") trimStartSec = body.trimStartSec;
          if (typeof body.trimEndSec === "number") trimEndSec = body.trimEndSec;
          diarize = body.diarize !== false;
          translateTo = (String(body.translateTo || "none") as SttTranslateTarget) || "none";
          maxWordsPerLine = Math.max(0, Math.min(30, Number(body.maxWordsPerLine) || 0));
        }

        if (rawBuf.length < 64) {
          return res.status(400).json({ error: "Audio payload is empty." });
        }

        res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
        res.setHeader("Cache-Control", "no-cache, no-transform");
        res.setHeader("Connection", "keep-alive");
        res.setHeader("X-Accel-Buffering", "no");
        res.flushHeaders?.();

        const writeSse = (event: string, data: unknown) => {
          if (res.writableEnded || abortCtrl.signal.aborted) return;
          res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
        };

        const decoded = await decodeMediaBufferTo16kPcm(
          rawBuf,
          ext,
          trimStartSec,
          trimEndSec
        );
        const offsetSec = typeof trimStartSec === "number" && trimStartSec > 0 ? trimStartSec : 0;

        writeSse("meta", {
          durationSec: decoded.durationSec,
          waveformPeaks: decoded.waveformPeaks,
          peaksPerSec: decoded.peaksPerSec,
          offsetSec,
        });

        const result = await transcribeAudioKeyless({
          pcm: decoded.pcm,
          durationSec: decoded.durationSec,
          offsetSec,
          language,
          modelMode,
          diarize,
          translateTo,
          maxWordsPerLine,
          waveformPeaks: decoded.waveformPeaks,
          peaksPerSec: decoded.peaksPerSec,
          signal: abortCtrl.signal,
          onSegment: (seg) => writeSse("segment", seg),
        });

        writeSse("done", {
          segments: result.segments,
          speakers: result.speakers,
          durationSec: result.durationSec,
          modelUsed: result.modelUsed,
          languageUsed: result.languageUsed,
        });
        if (!res.writableEnded) res.end();
      } catch (err) {
        if (abortCtrl.signal.aborted) {
          if (!res.writableEnded) res.end();
          return;
        }
        console.error("STT transcribe-stream error:", err);
        const message = err instanceof Error ? err.message : "Speech-to-Text failed.";
        if (!res.headersSent) {
          res.status(500).json({ error: message });
        } else if (!res.writableEnded) {
          res.write(`event: error\ndata: ${JSON.stringify({ error: message })}\n\n`);
          res.end();
        }
      }
    }
  );

  // Kiri-Style Smart Batch Translation for STT transcript lines
  app.post("/api/stt/translate", async (req, res) => {
    try {
      const { lines, sourceLang = "auto", targetLang = "km", dramaGenre = "general" } = req.body ?? {};
      if (!Array.isArray(lines) || lines.length === 0) {
        return res.status(400).json({ error: "Transcript lines are required." });
      }
      const smartRes = await translateLinesWithSmartContext({
        items: lines.map((l: { id?: string; text?: string; speakerName?: string; speakerGender?: string }) => ({
          id: String(l.id || ""),
          text: String(l.text || ""),
          speakerName: l.speakerName ? String(l.speakerName) : undefined,
          speakerGender: l.speakerGender ? String(l.speakerGender) : undefined,
        })),
        sourceLang: String(sourceLang || "auto"),
        targetLang: String(targetLang || "km"),
        dramaGenre: String(dramaGenre || "general"),
        preferGemini: true,
      });
      res.json({
        engineUsed: smartRes.engineUsed,
        translations: Array.from(smartRes.translations.entries()).map(([id, val]) => ({
          id,
          translatedText: val.translatedText,
          ...(val.correctedSourceText ? { correctedSourceText: val.correctedSourceText } : {}),
        })),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Translation failed.",
      });
    }
  });

  // Serve persisted Custom Cloned Voice WAV samples safely
  app.get("/assets/custom-voices/:filename", (req, res) => {
    const filename = String(req.params.filename || "");
    if (!isValidCustomVoiceFilename(filename)) {
      return res.status(400).json({ error: "Invalid voice filename." });
    }
    const absPath = path.join(getCustomVoicesDir(), filename);
    if (!fs.existsSync(absPath)) {
      return res.status(404).json({ error: "Custom voice audio not found." });
    }
    res.setHeader("Content-Type", "audio/wav");
    res.setHeader("Cache-Control", "public, max-age=86400");
    fs.createReadStream(absPath).pipe(res);
  });

  // Kiri-Style Keyless Voice Cloning: List saved custom cloned voices
  app.get("/api/voice-clone/list", (_req, res) => {
    try {
      res.json({ voices: listCustomVoices() });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : "Failed listing custom cloned voices.",
      });
    }
  });

  // Kiri-Style Keyless Voice Cloning: Analyze uploaded/recorded sample (waveform, acoustic gender/pitch, preview WAV)
  app.post(
    "/api/voice-clone/analyze-sample",
    express.raw({ type: "application/octet-stream", limit: "150mb" }),
    async (req, res) => {
      try {
        const rawBuf = req.body;
        if (!Buffer.isBuffer(rawBuf) || rawBuf.length < 64) {
          return res.status(400).json({ error: "Empty audio sample payload." });
        }
        const ext = String(req.query.ext || ".wav").replace(/[^a-zA-Z0-9.]/g, "") || ".wav";
        const prepared = await prepareCleanCloneSampleWav({
          inputBuffer: rawBuf,
          extHint: ext,
          maxDurationSec: 60,
        });
        req.body = undefined;
        res.json({
          durationSec: prepared.durationSec,
          waveformPeaks: prepared.waveformPeaks,
          pitchHz: prepared.pitchHz,
          detectedGender: prepared.detectedGender,
          detectedAgeGroup: prepared.detectedAgeGroup,
          wavBase64: prepared.wavBuffer.toString("base64"),
        });
      } catch (err) {
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed analyzing voice sample.",
        });
      }
    }
  );

  // Kiri-Style Keyless Voice Cloning: Create & persist custom voice clone (automatic Whisper refText + 48kHz clean WAV + background VoxCPM2 upload)
  app.post(
    "/api/voice-clone/create",
    express.raw({ type: "application/octet-stream", limit: "150mb" }),
    async (req, res) => {
      try {
        let rawBuf: Buffer;
        let ext = ".wav";
        let name = "";
        let gender: "auto" | "female" | "male" = "auto";
        let ageGroup: "auto" | "child" | "teen" | "adult" | "senior" = "auto";
        let languageHint: SttLanguage = "auto";
        let refText = "";
        let trimStartSec: number | undefined;
        let trimEndSec: number | undefined;
        let autoTranscribe = true;

        if (Buffer.isBuffer(req.body)) {
          rawBuf = req.body;
          ext = String(req.query.ext || ".wav").replace(/[^a-zA-Z0-9.]/g, "") || ".wav";
          name = String(req.query.name || "").trim();
          const g = String(req.query.gender || "auto");
          gender = g === "female" || g === "male" ? g : "auto";
          const a = String(req.query.ageGroup || "auto");
          ageGroup =
            a === "child" || a === "teen" || a === "adult" || a === "senior" ? a : "auto";
          languageHint = (String(req.query.language || "auto") as SttLanguage) || "auto";
          refText = String(req.query.refText || "").trim();
          const ts = Number(req.query.trimStartSec);
          const te = Number(req.query.trimEndSec);
          if (Number.isFinite(ts) && ts >= 0) trimStartSec = ts;
          if (Number.isFinite(te) && te > 0) trimEndSec = te;
          autoTranscribe = String(req.query.autoTranscribe ?? "true") !== "false";
          req.body = undefined;
        } else {
          const body = (req.body ?? {}) as Record<string, unknown>;
          const b64 = String(body.audioBase64 || "");
          if (!b64) {
            return res.status(400).json({ error: "Audio sample payload is required." });
          }
          rawBuf = Buffer.from(b64, "base64");
          ext = String(body.ext || ".wav");
          name = String(body.name || "").trim();
          const g = String(body.gender || "auto");
          gender = g === "female" || g === "male" ? g : "auto";
          const a = String(body.ageGroup || "auto");
          ageGroup =
            a === "child" || a === "teen" || a === "adult" || a === "senior" ? a : "auto";
          languageHint = (String(body.language || "auto") as SttLanguage) || "auto";
          refText = String(body.refText || "").trim();
          if (typeof body.trimStartSec === "number") trimStartSec = body.trimStartSec;
          if (typeof body.trimEndSec === "number") trimEndSec = body.trimEndSec;
          autoTranscribe = body.autoTranscribe !== false;
        }

        if (rawBuf.length < 128) {
          return res.status(400).json({ error: "Audio sample is empty." });
        }

        const record = await createCustomClonedVoice({
          inputBuffer: rawBuf,
          extHint: ext,
          name,
          gender,
          ageGroup,
          languageHint,
          refText,
          trimStartSec,
          trimEndSec,
          autoTranscribe,
        });

        // Pre-warm upload onto VoxCPM2 Zero-Shot server in background so first generation is instant
        const absWavPath = resolveCustomVoicePath(record.sampleUrl);
        if (absWavPath) {
          void prepareVoxCpmRefWav(absWavPath)
            .then((cleanPath) => uploadAudioToGradioSpace(VOXCPM_PRIMARY_URL, cleanPath))
            .catch(() => {});
        }

        res.json({ voice: record });
      } catch (err) {
        console.error("Voice clone create error:", err);
        res.status(500).json({
          error: err instanceof Error ? err.message : "Failed creating cloned voice.",
        });
      }
    }
  );

  // Update saved custom cloned voice metadata
  app.patch("/api/voice-clone/:id", (req, res) => {
    const id = String(req.params.id || "");
    const updated = updateCustomVoiceMetadata(id, req.body ?? {});
    if (!updated) {
      return res.status(404).json({ error: "Cloned voice not found." });
    }
    res.json({ voice: updated });
  });

  // Delete saved custom cloned voice
  app.delete("/api/voice-clone/:id", (req, res) => {
    const id = String(req.params.id || "");
    const removed = deleteCustomVoice(id);
    if (!removed) {
      return res.status(404).json({ error: "Cloned voice not found." });
    }
    res.json({ deleted: true, id });
  });

  // Kiri-Style Keyless Voice Cloning: Synthesize speech from cloned voice (WAV or MP3 + speed/pitch control)
  app.post("/api/voice-clone/generate", async (req, res) => {
    try {
      const {
        voiceId = "",
        voiceName = "Cloned Voice",
        sampleUrl = "",
        refText = "",
        gender = "female",
        ageGroup = "adult",
        ageYears,
        text = "",
        emotion = "natural",
        breathLevel = "natural",
        preset = "storyteller",
        style = "",
        persona = "",
        engine = "auto",
        speedRate = 1.0,
        pitchSemitones = 0,
        outputFormat = "mp3",
      } = req.body ?? {};

      const cleanText = sanitizeTextForSpeech(String(text || ""));
      if (!cleanText) {
        return res.status(400).json({ error: "សូមបញ្ចូលអត្ថបទដើម្បីបង្កើតសំឡេង។" });
      }

      const customVoice = voiceId ? getCustomVoiceById(String(voiceId)) : undefined;
      const effectiveSampleUrl = customVoice?.sampleUrl || String(sampleUrl || "");
      const effectiveRefText = customVoice?.refText || String(refText || "");
      const effectiveVoiceName = customVoice?.name || String(voiceName || "Custom Clone");
      const effectiveGender = customVoice?.gender || String(gender || "female");
      const effectiveAgeGroup = customVoice?.ageGroup || String(ageGroup || "adult");

      const synthResult = await (async () => {
        const result = await synthesizeSingleCueOnServer({
          text: cleanText,
          voiceName: effectiveVoiceName,
          sampleUrl: effectiveSampleUrl,
          refText: effectiveRefText,
          gender: effectiveGender,
          ageGroup: effectiveAgeGroup,
          ageYears: customVoice?.ageYears ?? ageYears,
          emotion,
          breathLevel,
          preset,
          style,
          persona: customVoice?.conversationalPersona || persona,
          engine,
          targetPitchHz: customVoice?.pitchHz,
        } as SynthesizeCueInput & { targetPitchHz?: number });
        return result;
      })();

      let finalWavBuf: Buffer = Buffer.from(synthResult.audioBase64, "base64");
      const numSpeed = Number(speedRate) || 1.0;
      const numPitch = Number(pitchSemitones) || 0;
      if (Math.abs(numSpeed - 1.0) >= 0.015 || Math.abs(numPitch) >= 0.15) {
        finalWavBuf = await applySpeedAndPitchToWav(finalWavBuf, numSpeed, numPitch);
        finalWavBuf = levelPcmWavActiveSpeech(
          trimWavLeadingTrailingSilence(finalWavBuf),
          -16.0,
          -1.5
        );
      }

      const finalDurationSec = getWavDurationSec(finalWavBuf);
      const wantMp3 = String(outputFormat).toLowerCase() === "mp3";
      if (wantMp3) {
        const mp3Buf = await transcodeWavToMp3(finalWavBuf);
        return res.json({
          audioBase64: mp3Buf.toString("base64"),
          mimeType: "audio/mpeg",
          format: "mp3",
          wavBase64: finalWavBuf.toString("base64"),
          durationSec: finalDurationSec,
          engineUsed: synthResult.engineUsed,
          voiceName: effectiveVoiceName,
          fallbackReason: synthResult.fallbackReason,
        });
      }

      res.json({
        audioBase64: finalWavBuf.toString("base64"),
        mimeType: "audio/wav",
        format: "wav",
        durationSec: finalDurationSec,
        engineUsed: synthResult.engineUsed,
        voiceName: effectiveVoiceName,
        fallbackReason: synthResult.fallbackReason,
      });
    } catch (err) {
      const explicitCode = (err as { statusCode?: number })?.statusCode;
      const formatted = parseFriendlyApiError(err);
      const status = explicitCode || formatted.statusCode;
      if (status === 429 || status === 503 || status === 504) {
        console.warn("Voice clone generate notice:", formatted.message);
      } else {
        console.error("Voice clone generate error:", err);
      }
      res.status(status).json({ error: formatted.message });
    }
  });

  // Never let unmatched /api routes or Express body-parser errors return HTML <!doctype ...>
  app.use("/api", (_req, res) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  app.use(
    (
      err: unknown,
      req: express.Request,
      res: express.Response,
      next: express.NextFunction
    ) => {
      if (req.path.startsWith("/api")) {
        if (res.headersSent) return;
        const errObj = err as { status?: number; statusCode?: number };
        const status = Number(errObj?.status || errObj?.statusCode || 500);
        const message =
          err instanceof Error ? err.message : "Internal API error";
        res
          .status(status >= 400 && status < 600 ? status : 500)
          .json({ error: message });
        return;
      }
      next(err);
    }
  );

  if (!IS_PROD) {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`ApsaraDub 8K Studio running on http://0.0.0.0:${PORT}`);
  });
}

createApp();
