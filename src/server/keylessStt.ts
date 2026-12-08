import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import { env, pipeline, Tensor } from "@huggingface/transformers";

const execFileAsync = promisify(execFile);

// Store downloaded ONNX weights in /tmp so node_modules stays clean
env.cacheDir = path.join(os.tmpdir(), "apsaradub-hf-cache");
env.allowLocalModels = true;

export type SttLanguage = "auto" | "km" | "zh" | "en" | "th" | "vi" | "ja" | "ko";
export type SttModelMode = "fast" | "balanced" | "accurate" | "khmer";
export type SttTranslateTarget = "none" | "km" | "en" | "zh";

export interface SttSpeakerInfo {
  id: string;
  name: string;
  color: string;
  gender: "female" | "male";
  ageGroup: "child" | "teen" | "adult" | "senior";
}

export interface SttSegment {
  id: string;
  startSec: number;
  endSec: number;
  speakerId: string;
  speakerName: string;
  speakerColor: string;
  speakerGender: "female" | "male";
  speakerAgeGroup: "child" | "teen" | "adult" | "senior";
  text: string;
  translatedText?: string;
  emotion?: string;
}

export interface SttTranscriptionResult {
  segments: SttSegment[];
  speakers: SttSpeakerInfo[];
  durationSec: number;
  modelUsed: string;
  languageUsed: string;
  waveformPeaks: number[];
  peaksPerSec: number;
}

const SPEAKER_COLORS = [
  "#f59e0b",
  "#38bdf8",
  "#10b981",
  "#a78bfa",
  "#fb7185",
  "#2dd4bf",
];

const LANG_ENGLISH_NAMES: Record<Exclude<SttLanguage, "auto">, string> = {
  km: "Cambodian Khmer",
  zh: "Mandarin Chinese",
  en: "English",
  th: "Thai",
  vi: "Vietnamese",
  ja: "Japanese",
  ko: "Korean",
};

let sharedGeminiAi: GoogleGenAI | null = null;
let sharedGeminiKey = "";
let geminiAudioCooldownUntil = 0;
let geminiTextCooldownUntil = 0;

function getGeminiClient(): GoogleGenAI | null {
  const key = process.env.GEMINI_API_KEY?.trim() || "";
  if (!key) return null;
  if (!sharedGeminiAi || sharedGeminiKey !== key) {
    sharedGeminiKey = key;
    sharedGeminiAi = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return sharedGeminiAi;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const whisperPipelineCache = new Map<string, Promise<any>>();

// Serialize ONNX Runtime Whisper inference calls so parallel Studio chunks never contend/crash
let whisperMutexTail: Promise<void> = Promise.resolve();
async function runWithWhisperMutex<T>(fn: () => Promise<T>): Promise<T> {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const prev = whisperMutexTail;
  whisperMutexTail = prev.then(() => gate, () => gate);
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function getWhisperPipeline(modelId: string): Promise<any> {
  const existing = whisperPipelineCache.get(modelId);
  if (existing) return existing;

  const loader = pipeline("automatic-speech-recognition", modelId, {
    dtype: "q8",
    session_options: {
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
    },
  }).catch((err) => {
    whisperPipelineCache.delete(modelId);
    throw err;
  });

  whisperPipelineCache.set(modelId, loader);
  return loader;
}

export function resolveWhisperModelId(
  language: SttLanguage,
  modelMode: SttModelMode
): string {
  if (language === "km" || modelMode === "khmer") {
    return "uddompang/whisper-small-khmer-v2-onnx";
  }
  if (modelMode === "fast") {
    return "Xenova/whisper-tiny";
  }
  return "Xenova/whisper-base";
}

function encodeFloat32PcmToWavBuffer(pcm: Float32Array, sampleRate = 16000): Buffer {
  const dataBytes = pcm.length * 2;
  const buf = Buffer.allocUnsafe(44 + dataBytes);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8);
  buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < pcm.length; i++) {
    const clamped = Math.max(-1, Math.min(1, pcm[i]));
    buf.writeInt16LE(clamped < 0 ? clamped * 32768 : clamped * 32767, 44 + i * 2);
  }
  return buf;
}

export function computeWaveformPeaksFromPcm(
  pcm: Float32Array,
  sampleRate = 16000,
  peaksPerSec = 35
): number[] {
  const durationSec = pcm.length / sampleRate;
  const totalPeaks = Math.max(40, Math.ceil(durationSec * peaksPerSec));
  const samplesPerPeak = Math.max(1, Math.floor(pcm.length / totalPeaks));
  const peaks = new Array<number>(totalPeaks);
  const stride = Math.max(1, Math.floor(samplesPerPeak / 16));
  for (let i = 0; i < totalPeaks; i++) {
    const start = i * samplesPerPeak;
    const end = Math.min(pcm.length, start + samplesPerPeak);
    let maxVal = 0;
    for (let j = start; j < end; j += stride) {
      const v = Math.abs(pcm[j]);
      if (v > maxVal) maxVal = v;
    }
    peaks[i] = Math.min(1, Math.max(0.02, Number(maxVal.toFixed(3))));
  }
  return peaks;
}

export async function decodeMediaBufferTo16kPcm(
  inputBuffer: Buffer,
  extHint = ".wav",
  trimStartSec?: number,
  trimEndSec?: number
): Promise<{ pcm: Float32Array; durationSec: number; waveformPeaks: number[]; peaksPerSec: number }> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-stt-"));
  const safeExt = extHint.startsWith(".") ? extHint : `.${extHint}`;
  const inPath = path.join(tmpDir, `input${safeExt || ".wav"}`);
  const outPath = path.join(tmpDir, "audio16k.f32");

  try {
    fs.writeFileSync(inPath, inputBuffer);
    const baseArgs: string[] = ["-y"];
    if (typeof trimStartSec === "number" && Number.isFinite(trimStartSec) && trimStartSec > 0) {
      baseArgs.push("-ss", trimStartSec.toFixed(3));
    }
    if (
      typeof trimEndSec === "number" &&
      Number.isFinite(trimEndSec) &&
      trimEndSec > (trimStartSec || 0) + 0.2
    ) {
      baseArgs.push("-to", trimEndSec.toFixed(3));
    }
    baseArgs.push("-i", inPath, "-vn");

    // Preserve 65Hz+ low male fundamental while lifting quiet dialogue dynamically
    const dynamicFilterArgs = [
      ...baseArgs,
      "-af",
      "highpass=f=65,lowpass=f=7600,dynaudnorm=f=150:g=13:p=0.9:m=8",
      "-ar",
      "16000",
      "-ac",
      "1",
      "-f",
      "f32le",
      "-acodec",
      "pcm_f32le",
      outPath,
    ];
    try {
      await execFileAsync("ffmpeg", dynamicFilterArgs, { timeout: 60000 });
    } catch {
      try {
        await execFileAsync(
          "ffmpeg",
          [
            ...baseArgs,
            "-af",
            "highpass=f=65,lowpass=f=7600,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            outPath,
          ],
          { timeout: 60000 }
        );
      } catch {
        await execFileAsync(
          "ffmpeg",
          [
            ...baseArgs,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            outPath,
          ],
          { timeout: 60000 }
        );
      }
    }
    const rawPcm = fs.readFileSync(outPath);
    const sampleCount = Math.floor(rawPcm.byteLength / 4);
    const pcm = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      pcm[i] = rawPcm.readFloatLE(i * 4);
    }
    const durationSec = Number((pcm.length / 16000).toFixed(2));
    const peaksPerSec = 35;
    const waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, peaksPerSec);
    return { pcm, durationSec, waveformPeaks, peaksPerSec };
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

export async function decodeMediaBufferToWavPreview(
  inputBuffer: Buffer,
  extHint = ".mp4"
): Promise<{ wavBuffer: Buffer; pcm: Float32Array; durationSec: number; waveformPeaks: number[]; peaksPerSec: number }> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "apsaradub-stt-prev-"));
  const safeExt = extHint.startsWith(".") ? extHint : `.${extHint}`;
  const inPath = path.join(tmpDir, `input${safeExt || ".mp4"}`);
  const wavPath = path.join(tmpDir, "preview.wav");
  const f32Path = path.join(tmpDir, "audio16k.f32");

  try {
    fs.writeFileSync(inPath, inputBuffer);
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", inPath, "-vn", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", wavPath],
      { timeout: 60000 }
    );
    await execFileAsync(
      "ffmpeg",
      ["-y", "-i", wavPath, "-ar", "16000", "-ac", "1", "-f", "f32le", "-acodec", "pcm_f32le", f32Path],
      { timeout: 45000 }
    );
    const wavBuffer = fs.readFileSync(wavPath);
    const rawPcm = fs.readFileSync(f32Path);
    const sampleCount = Math.floor(rawPcm.byteLength / 4);
    const pcm = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      pcm[i] = rawPcm.readFloatLE(i * 4);
    }
    const durationSec = Number((pcm.length / 16000).toFixed(2));
    const peaksPerSec = 35;
    const waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, peaksPerSec);
    return { wavBuffer, pcm, durationSec, waveformPeaks, peaksPerSec };
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

interface RawVadWindow {
  startSec: number;
  endSec: number;
  rms: number;
  medianPitchHz: number;
  voicedFrames: number;
  zcr: number;
}

function estimateFramePitchHz(
  pcm: Float32Array,
  startIdx: number,
  frameLen: number,
  sampleRate = 16000
): number {
  const minLag = Math.floor(sampleRate / 340); // ~47 samples (~340 Hz upper F0)
  const maxLag = Math.min(Math.floor(frameLen / 2) - 2, Math.floor(sampleRate / 72)); // ~222 samples (~72 Hz lower F0)
  const halfWin = frameLen - maxLag - 2;
  if (halfWin < 64 || maxLag <= minLag) return 0;

  let energy = 0;
  for (let i = 0; i < frameLen; i++) {
    const v = pcm[startIdx + i] || 0;
    energy += v * v;
  }
  const rms = Math.sqrt(energy / frameLen);
  if (rms < 0.01) return 0;

  // YIN CMNDF with strict threshold + sub-harmonic octave check to prevent 2x pitch errors on male voices
  const yin = new Float32Array(maxLag + 1);
  yin[0] = 1;
  let runningSum = 0;
  for (let tau = 1; tau <= maxLag; tau++) {
    let diffSq = 0;
    for (let i = 0; i < halfWin; i += 2) {
      const delta = pcm[startIdx + i] - pcm[startIdx + i + tau];
      diffSq += delta * delta;
    }
    runningSum += diffSq;
    yin[tau] = runningSum > 1e-9 ? (diffSq * tau) / runningSum : 1;
  }

  let chosenTau = 0;
  const yinThreshold = 0.1;
  for (let tau = minLag; tau <= maxLag; tau++) {
    if (yin[tau] < yinThreshold) {
      while (tau + 1 <= maxLag && yin[tau + 1] < yin[tau]) {
        tau++;
      }
      chosenTau = tau;
      break;
    }
  }

  if (chosenTau === 0) {
    let minVal = 0.26;
    for (let tau = minLag; tau <= maxLag; tau++) {
      if (yin[tau] < minVal) {
        minVal = yin[tau];
        chosenTau = tau;
      }
    }
  }

  // Guard against octave doubling: if 2*chosenTau has a significantly deeper YIN dip, that's the true F0
  if (chosenTau > 0 && chosenTau * 2 <= maxLag) {
    const doubleCenter = chosenTau * 2;
    const scanStart = Math.max(minLag, Math.floor(doubleCenter * 0.92));
    const scanEnd = Math.min(maxLag, Math.ceil(doubleCenter * 1.08));
    let bestSubTau = 0;
    let bestSubVal = yin[chosenTau] * 0.72;
    for (let t = scanStart; t <= scanEnd; t++) {
      if (yin[t] < bestSubVal && yin[t] < 0.14) {
        bestSubVal = yin[t];
        bestSubTau = t;
      }
    }
    if (bestSubTau > 0) {
      while (bestSubTau + 1 <= maxLag && yin[bestSubTau + 1] < yin[bestSubTau]) {
        bestSubTau++;
      }
      chosenTau = bestSubTau;
    }
  }

  if (chosenTau <= 0) return 0;
  return sampleRate / chosenTau;
}

function analyzeAcousticFeatures(
  pcm: Float32Array,
  startSec: number,
  endSec: number,
  sampleRate = 16000
): { rms: number; medianPitchHz: number; voicedFrames: number; zcr: number } {
  const s = Math.max(0, Math.floor(startSec * sampleRate));
  const e = Math.min(pcm.length, Math.floor(endSec * sampleRate));
  const len = e - s;
  if (len <= 160) return { rms: 0, medianPitchHz: 0, voicedFrames: 0, zcr: 0 };

  let sumSq = 0;
  let crossings = 0;
  for (let i = s; i < e; i++) {
    const v = pcm[i];
    sumSq += v * v;
    if (i > s && ((pcm[i - 1] >= 0 && v < 0) || (pcm[i - 1] < 0 && v >= 0))) {
      crossings++;
    }
  }
  const rms = Math.sqrt(sumSq / len);
  const zcr = crossings / len;

  const frameLen = 640; // 40ms at 16kHz
  const hop = 480; // 30ms
  const pitches: number[] = [];
  for (let pos = s; pos + frameLen <= e && pitches.length < 48; pos += hop) {
    const f0 = estimateFramePitchHz(pcm, pos, frameLen, sampleRate);
    if (f0 > 0) pitches.push(f0);
  }
  pitches.sort((a, b) => a - b);
  const medianPitchHz =
    pitches.length > 0 ? pitches[Math.floor(pitches.length / 2)] : 0;

  return { rms, medianPitchHz, voicedFrames: pitches.length, zcr };
}

export function detectVadWindows(
  pcm: Float32Array,
  sampleRate = 16000
): RawVadWindow[] {
  const totalDur = pcm.length / sampleRate;
  if (totalDur < 0.2) return [];

  const frameSize = Math.floor(sampleRate * 0.04); // 40ms frames
  const frameCount = Math.floor(pcm.length / frameSize);
  if (frameCount < 4) return [];

  const frameRms = new Float32Array(frameCount);
  let maxFrameRms = 0;
  for (let f = 0; f < frameCount; f++) {
    const base = f * frameSize;
    let sumSq = 0;
    for (let i = 0; i < frameSize; i++) {
      const v = pcm[base + i];
      sumSq += v * v;
    }
    const r = Math.sqrt(sumSq / frameSize);
    frameRms[f] = r;
    if (r > maxFrameRms) maxFrameRms = r;
  }

  if (maxFrameRms < 0.0012) {
    return [];
  }

  // Percentile-based adaptive noise floor so a single loud peak never hides quiet dialogue
  const sortedRms = Float32Array.from(frameRms).sort();
  const noiseFloor = sortedRms[Math.floor(frameCount * 0.15)] || 0;
  const speechRef = sortedRms[Math.floor(frameCount * 0.92)] || maxFrameRms;
  const threshold = Math.max(
    0.0028,
    Math.min(0.024, Math.max(noiseFloor * 1.85, speechRef * 0.07))
  );

  const minSilenceFrames = 13; // ~520ms pause splits distinct turns while keeping intra-sentence commas intact
  const maxSegFrames = Math.floor(10.0 / 0.04);
  const minSplitSearchFrames = Math.floor(4.5 / 0.04);

  const rawWindows: Array<{ startFrame: number; endFrame: number }> = [];
  let inSpeech = false;
  let segStart = 0;
  let silenceRun = 0;
  let lastActive = 0;

  for (let f = 0; f < frameCount; f++) {
    const active = frameRms[f] >= threshold;
    if (active) {
      if (!inSpeech) {
        inSpeech = true;
        segStart = Math.max(0, f - 2);
      }
      lastActive = f;
      silenceRun = 0;
      if (f - segStart >= maxSegFrames) {
        let bestCut = f + 1;
        let minDipRms = Infinity;
        for (let k = segStart + minSplitSearchFrames; k <= f; k++) {
          if (frameRms[k] < minDipRms) {
            minDipRms = frameRms[k];
            bestCut = k + 1;
          }
        }
        rawWindows.push({ startFrame: segStart, endFrame: Math.min(frameCount, bestCut) });
        segStart = Math.max(0, bestCut - 1);
        lastActive = Math.max(segStart, f);
        if (f - segStart < 2) {
          inSpeech = false;
        }
      }
    } else if (inSpeech) {
      silenceRun++;
      if (silenceRun >= minSilenceFrames) {
        const endF = Math.min(frameCount, lastActive + 3);
        if ((endF - segStart) * 0.04 >= 0.22) {
          rawWindows.push({ startFrame: segStart, endFrame: endF });
        }
        inSpeech = false;
        silenceRun = 0;
      }
    }
  }
  if (inSpeech) {
    const endF = Math.min(frameCount, lastActive + 3);
    if ((endF - segStart) * 0.04 >= 0.22) {
      rawWindows.push({ startFrame: segStart, endFrame: endF });
    }
  }

  if (rawWindows.length === 0 && maxFrameRms >= 0.0012) {
    rawWindows.push({ startFrame: 0, endFrame: frameCount });
  }

  // Merge neighboring fragments from the SAME speaker separated by a brief comma pause (<0.58s)
  const rawWithFeat = rawWindows.map((w) => {
    const startSec = Number((w.startFrame * 0.04).toFixed(2));
    const endSec = Number(Math.min(totalDur, w.endFrame * 0.04).toFixed(2));
    const feat = analyzeAcousticFeatures(pcm, startSec, endSec, sampleRate);
    return { startFrame: w.startFrame, endFrame: w.endFrame, startSec, endSec, ...feat };
  });

  const merged: typeof rawWithFeat = [];
  for (const w of rawWithFeat) {
    const prev = merged[merged.length - 1];
    if (prev) {
      const gapSec = w.startSec - prev.endSec;
      const mergedDurSec = w.endSec - prev.startSec;
      const prevDurSec = prev.endSec - prev.startSec;
      const curDurSec = w.endSec - w.startSec;
      const crossesGender =
        prev.medianPitchHz > 0 &&
        w.medianPitchHz > 0 &&
        ((prev.medianPitchHz > 172 && w.medianPitchHz < 150) ||
          (prev.medianPitchHz < 150 && w.medianPitchHz > 172));
      const samePitch =
        !crossesGender &&
        (prev.medianPitchHz === 0 ||
          w.medianPitchHz === 0 ||
          Math.abs(prev.medianPitchHz - w.medianPitchHz) <= 28);
      if (
        samePitch &&
        gapSec <= 1.35 &&
        mergedDurSec <= 13.0
      ) {
        prev.endFrame = w.endFrame;
        prev.endSec = w.endSec;
        const feat = analyzeAcousticFeatures(pcm, prev.startSec, prev.endSec, sampleRate);
        prev.rms = feat.rms;
        prev.medianPitchHz = feat.medianPitchHz;
        prev.voicedFrames = feat.voicedFrames;
        prev.zcr = feat.zcr;
        continue;
      }
    }
    merged.push({ ...w });
  }

  return merged.map(({ startSec, endSec, rms, medianPitchHz, voicedFrames, zcr }) => ({
    startSec,
    endSec,
    rms,
    medianPitchHz,
    voicedFrames,
    zcr,
  }));
}

function buildKhmerSpeakerName(
  gender: "female" | "male",
  ageGroup: SttSpeakerInfo["ageGroup"],
  idx: number,
  dramaNaming: boolean,
  roleCounter: Map<string, number>
): string {
  const khDigits = ["១", "២", "៣", "៤", "៥", "៦", "៧", "៨"];
  if (!dramaNaming) {
    return `អ្នកនិយាយ ${khDigits[idx] || idx + 1}`;
  }
  const baseLabel =
    ageGroup === "child"
      ? gender === "female"
        ? "ក្មេងស្រី"
        : "ក្មេងប្រុស"
      : ageGroup === "senior"
      ? gender === "female"
        ? "លោកយាយ"
        : "លោកតា"
      : gender === "female"
      ? "តួស្រី"
      : "តួប្រុស";
  const count = (roleCounter.get(baseLabel) || 0) + 1;
  roleCounter.set(baseLabel, count);
  return `${baseLabel} ${khDigits[count - 1] || count}`;
}

function clusterSpeakersFromWindows(
  windows: RawVadWindow[],
  diarize: boolean,
  dramaNaming = false
): {
  assignments: SttSpeakerInfo[];
  speakers: SttSpeakerInfo[];
} {
  if (!diarize || windows.length === 0) {
    const solo: SttSpeakerInfo = {
      id: "spk_1",
      name: dramaNaming ? "តួស្រី ១" : "អ្នកនិយាយ ១",
      color: SPEAKER_COLORS[0],
      gender: "female",
      ageGroup: "adult",
    };
    return {
      assignments: windows.map(() => solo),
      speakers: [solo],
    };
  }

  interface Cluster {
    info: SttSpeakerInfo;
    pitchSum: number;
    pitchCount: number;
    zcrSum: number;
    count: number;
  }

  const clusters: Cluster[] = [];
  const assignments: SttSpeakerInfo[] = [];
  const roleCounter = new Map<string, number>();

  for (const w of windows) {
    const segDur = Math.max(0.2, w.endSec - w.startSec);
    const hasReliablePitch = w.medianPitchHz > 0 && w.voicedFrames >= 3;
    const isUnvoicedOrTiny =
      w.voicedFrames < 3 || w.medianPitchHz === 0 || (segDur < 0.7 && w.voicedFrames < 4);
    const maxDist = segDur < 1.0 ? 38 : 26;

    let matched: Cluster | null = null;
    let bestScore = Infinity;

    for (const cl of clusters) {
      const avgPitch = cl.pitchCount > 0 ? cl.pitchSum / cl.pitchCount : 0;
      const avgZcr = cl.zcrSum / cl.count;
      let dist = Math.abs(w.zcr - avgZcr) * 220;
      if (hasReliablePitch && avgPitch > 0) {
        const pitchRatioDiff =
          (Math.abs(w.medianPitchHz - avgPitch) / Math.max(95, avgPitch)) * 195;
        const crossGender =
          (w.medianPitchHz > 172 && avgPitch < 150) ||
          (w.medianPitchHz < 150 && avgPitch > 172);
        if (crossGender) continue;
        dist += pitchRatioDiff;
      }
      if (dist < maxDist && dist < bestScore) {
        bestScore = dist;
        matched = cl;
      }
    }

    if (!matched) {
      if (clusters.length >= 6 || (isUnvoicedOrTiny && clusters.length > 0)) {
        let fallback = clusters[0];
        let minDist = Infinity;
        for (const cl of clusters) {
          const avgPitch = cl.pitchCount > 0 ? cl.pitchSum / cl.pitchCount : 165;
          const d =
            w.medianPitchHz > 0
              ? Math.abs(w.medianPitchHz - avgPitch)
              : Math.abs(w.zcr - cl.zcrSum / cl.count) * 100;
          if (d < minDist) {
            minDist = d;
            fallback = cl;
          }
        }
        matched = fallback;
      } else {
        const idx = clusters.length;
        const isFemale = w.medianPitchHz === 0 ? idx % 2 === 0 : w.medianPitchHz > 162;
        const gender: "female" | "male" = isFemale ? "female" : "male";
        const ageGroup: SttSpeakerInfo["ageGroup"] =
          w.medianPitchHz > 285
            ? "child"
            : w.medianPitchHz > 250
            ? "teen"
            : w.medianPitchHz > 0 && w.medianPitchHz < 105
            ? "senior"
            : "adult";
        const info: SttSpeakerInfo = {
          id: `spk_${idx + 1}`,
          name: buildKhmerSpeakerName(gender, ageGroup, idx, dramaNaming, roleCounter),
          color: SPEAKER_COLORS[idx % SPEAKER_COLORS.length],
          gender,
          ageGroup,
        };
        matched = {
          info,
          pitchSum: 0,
          pitchCount: 0,
          zcrSum: 0,
          count: 0,
        };
        clusters.push(matched);
      }
    }

    if (hasReliablePitch) {
      matched.pitchSum += w.medianPitchHz;
      matched.pitchCount++;
    }
    matched.zcrSum += w.zcr;
    matched.count++;
    assignments.push(matched.info);
  }

  return {
    assignments,
    speakers: clusters.map((c) => c.info),
  };
}

const TRAD_TO_SIMP_MAP: Record<string, string> = {
  從: "从", 來: "来", 過: "过", 請: "请", 說: "说", 話: "话", 這: "这", 個: "个",
  對: "对", 為: "为", 們: "们", 麼: "么", 讓: "让", 沒: "没", 還: "还", 裡: "里",
  聽: "听", 見: "见", 錯: "错", 離: "离", 開: "开", 殺: "杀", 愛: "爱", 難: "难",
  點: "点", 動: "动", 聲: "声", 嗎: "吗", 誰: "谁", 幫: "帮", 給: "给", 問: "问",
  應: "应", 該: "该", 經: "经", 會: "会", 實: "实", 騙: "骗", 願: "愿", 歡: "欢",
  氣: "气", 憤: "愤", 救: "救", 進: "进", 後: "后", 頭: "头", 臉: "脸", 淚: "泪",
  邊: "边", 處: "处", 時: "时", 現: "现", 剛: "刚", 馬: "马", 別: "别", 幹: "干",
  東: "东", 樣: "样", 總: "总", 雖: "虽", 卻: "却", 許: "许", 准: "准", 師: "师",
  長: "长", 俠: "侠", 劍: "剑", 傷: "伤", 藥: "药", 醫: "医", 證: "证", 據: "据",
  裝: "装", 戲: "戏", 書: "书", 門: "门", 橋: "桥", 車: "车", 錢: "钱", 銀: "银",
  寶: "宝", 戰: "战", 勝: "胜", 敗: "败", 輸: "输", 贏: "赢", 驚: "惊", 亂: "乱",
  靜: "静", 鬧: "闹", 罵: "骂", 關: "关", 鎖: "锁", 尋: "寻", 帶: "带", 記: "记",
  認: "认", 識: "识", 塗: "涂", 聰: "聪", 厲: "厉", 強: "强", 壞: "坏", 醜: "丑",
  舊: "旧", 紅: "红", 藍: "蓝", 綠: "绿", 黃: "黄", 熱: "热", 涼: "凉", 餓: "饿",
  飽: "饱", 夢: "梦", 電話: "电话", 機: "机", 腦: "脑", 網: "网", 視: "视", 頻: "频",
  響: "响", 係: "系", 連: "连", 結: "结", 親: "亲", 報: "报", 復: "复", 謝: "谢",
  諒: "谅", 饒: "饶", 罰: "罚", 誤: "误", 懷: "怀", 賴: "赖", 負: "负", 責: "责",
  務: "务", 須: "须", 絕: "绝", 無: "无", 極: "极", 確: "确", 簡: "简", 終: "终",
  於: "于", 萬: "万", 億: "亿", 幾: "几", 雙: "双", 張: "张", 條: "条", 場: "场",
  頁: "页", 節: "节", 劇: "剧", 員: "员", 導: "导", 編: "编", 寫: "写", 讀: "读",
  聞: "闻", 講: "讲", 談: "谈", 兩: "两", 與: "与", 國: "国", 家: "家", 裡頭: "里头",
  這兒: "这儿", 那兒: "那儿", 怎麼: "怎么", 什麼: "什么", 為什麼: "为什么", 已經: "已经",
};

function normalizeTraditionalToSimplifiedBasic(input: string): string {
  if (!/[\u4E00-\u9FFF]/.test(input)) return input;
  let out = input;
  for (const ch of Object.keys(TRAD_TO_SIMP_MAP)) {
    if (out.includes(ch)) {
      out = out.split(ch).join(TRAD_TO_SIMP_MAP[ch]);
    }
  }
  return out;
}

function cleanDramaAsrTypos(raw: string): string {
  const simplified = normalizeTraditionalToSimplifiedBasic(String(raw || ""));
  return simplified
    .replace(/(求|请)(?:皇上|陛下|太后|大人)[明名][茶查]/g, (m) => m.slice(0, -2) + "明察")
    .replace(/(?:被|是)?冤往/g, (m) => m.replace("冤往", "冤枉"))
    .replace(/被[叛盼](过|了|你|我|他|她)?/g, (_m, sfx = "") => `背叛${sfx}`)
    .replace(/被判(过|了|你|我|他|她)/g, "背叛$1")
    .replace(/背[畔盼判]/g, "背叛")
    .replace(/(?:浴室房|預輸房|预输房|玉书房)/g, "御书房")
    .replace(/外[宣喧][华話话]/g, "外喧哗")
    .replace(/成何[提体][同统]/g, "成何体统")
    .replace(/皆人的话/g, "奸人的话")
    .replace(/尽在御书房/g, "竟在御书房")
    .replace(/放[四寺似]/g, "放肆")
    .replace(/无[里理]取闹/g, "无理取闹")
    .replace(/不[知之][好号]歹/g, "不知好歹")
    .replace(/[气起岂]有此理/g, "岂有此理")
    .replace(/比下|闭下/g, "陛下")
    .replace(/微成/g, "微臣")
    .replace(/成妾/g, "臣妾")
    .replace(/皇上吉祥/g, "皇上安好")
    .replace(/以经/g, "已经")
    .replace(/因该/g, "应该")
    .replace(/不知到/g, "不知道")
    .replace(/怎么克能/g, "怎么可能")
    .replace(/怎么会是/g, "怎么回事")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function cleanWhisperTranscriptText(raw: string): string {
  const cleaned = cleanDramaAsrTypos(
    String(raw || "")
      .replace(/\[(?:BLANK_AUDIO|SILENCE|MUSIC|APPLAUSE|NOISE|INAUDIBLE|SFX)\]/gi, "")
      .replace(/\((?:music|silence|applause|laughter|background music)\)/gi, "")
      .replace(/[♪♫]+/g, "")
      .replace(/^字幕\s*by\s*.*$/gim, "")
      .replace(
        /^(?:Thank you for watching\.?|Thanks for watching\.?|Please subscribe\.?|Amara\.org|Subtitles by .*|请不吝点赞.*|谢谢观看.*)$/gim,
        ""
      )
  );
  return cleaned;
}

function splitSentencesWithTimestamps(
  text: string,
  startSec: number,
  endSec: number
): Array<{ startSec: number; endSec: number; text: string }> {
  const clean = text.trim();
  if (!clean) return [];

  const rawParts = clean
    .split(/(?<=[。！？!?។])\s*|(?<=[.])\s+(?=[A-Z0-9"“'‘(\u4E00-\u9FFF\u1780-\u17FF])/)
    .map((p) => p.trim())
    .filter(Boolean);

  if (rawParts.length <= 1) {
    return [{ startSec, endSec, text: clean }];
  }

  const mergedParts: string[] = [];
  for (const part of rawParts) {
    const contentLen = part.replace(/[\s\p{P}\p{S}។៕ៗ]/gu, "").length;
    if (mergedParts.length > 0 && contentLen < 2) {
      mergedParts[mergedParts.length - 1] += ` ${part}`;
    } else {
      mergedParts.push(part);
    }
  }

  const totalDur = Math.max(0.4, endSec - startSec);
  if (mergedParts.length <= 1 || totalDur / mergedParts.length < 0.55) {
    return [{ startSec, endSec, text: clean }];
  }

  const totalChars = Math.max(
    1,
    mergedParts.reduce((acc, s) => acc + Math.max(1, s.length), 0)
  );
  let cursor = startSec;
  return mergedParts.map((part, idx) => {
    const share = (Math.max(1, part.length) / totalChars) * totalDur;
    const segStart = Number(cursor.toFixed(2));
    const segEnd =
      idx === mergedParts.length - 1
        ? Number(endSec.toFixed(2))
        : Number(Math.min(endSec, cursor + Math.max(0.42, share)).toFixed(2));
    cursor = segEnd;
    return {
      startSec: segStart,
      endSec: Math.max(segStart + 0.35, segEnd),
      text: part,
    };
  });
}

function splitTextByWordsLimit(
  text: string,
  startSec: number,
  endSec: number,
  maxWordsPerLine: number
): Array<{ startSec: number; endSec: number; text: string }> {
  if (!maxWordsPerLine || maxWordsPerLine <= 0) {
    return [{ startSec, endSec, text: text.trim() }];
  }
  const hasSpaces = /\s/.test(text);
  if (hasSpaces) {
    const words = text.split(/\s+/).filter(Boolean);
    if (words.length <= maxWordsPerLine) return [{ startSec, endSec, text }];
    const chunks: string[] = [];
    for (let i = 0; i < words.length; i += maxWordsPerLine) {
      chunks.push(words.slice(i, i + maxWordsPerLine).join(" "));
    }
    const dur = Math.max(0.4, endSec - startSec);
    const totalChars = Math.max(1, chunks.reduce((s, c) => s + c.length, 0));
    let cursor = startSec;
    return chunks.map((chunk, idx) => {
      const share = (chunk.length / totalChars) * dur;
      const segStart = Number(cursor.toFixed(2));
      const segEnd =
        idx === chunks.length - 1
          ? Number(endSec.toFixed(2))
          : Number(Math.min(endSec, cursor + share).toFixed(2));
      cursor = segEnd;
      return { startSec: segStart, endSec: Math.max(segStart + 0.3, segEnd), text: chunk };
    });
  }

  const charCap = Math.max(10, maxWordsPerLine * 3);
  if (text.length <= charCap) return [{ startSec, endSec, text }];
  const chunks: string[] = [];
  for (let i = 0; i < text.length; i += charCap) {
    chunks.push(text.slice(i, i + charCap));
  }
  const dur = Math.max(0.4, endSec - startSec);
  let cursor = startSec;
  return chunks.map((chunk, idx) => {
    const share = (chunk.length / text.length) * dur;
    const segStart = Number(cursor.toFixed(2));
    const segEnd =
      idx === chunks.length - 1
        ? Number(endSec.toFixed(2))
        : Number(Math.min(endSec, cursor + share).toFixed(2));
    cursor = segEnd;
    return { startSec: segStart, endSec: Math.max(segStart + 0.3, segEnd), text: chunk };
  });
}

const translationCache = new Map<string, string>();
const BROWSER_UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36";

function mapGoogleLangCode(code: string): string {
  switch (code) {
    case "auto":
      return "auto";
    case "zh":
    case "zh-CN":
      return "zh-CN";
    case "zh-TW":
      return "zh-TW";
    case "km":
      return "km";
    case "en":
      return "en";
    case "th":
      return "th";
    case "vi":
      return "vi";
    case "ja":
      return "ja";
    case "ko":
      return "ko";
    default:
      return "auto";
  }
}

function mapMyMemoryLang(code: string): string {
  switch (code) {
    case "zh":
    case "zh-CN":
      return "zh-CN";
    case "km":
      return "km";
    case "en":
      return "en";
    case "th":
      return "th";
    case "vi":
      return "vi";
    case "ja":
      return "ja";
    case "ko":
      return "ko";
    default:
      return "en";
  }
}

export function detectTextLanguageHint(text: string): "km" | "zh" | "en" | "th" | "ja" | "ko" {
  if (/[\u1780-\u17FF]/.test(text)) return "km";
  if (/[\u3040-\u30FF]/.test(text)) return "ja";
  if (/[\uAC00-\uD7AF]/.test(text)) return "ko";
  if (/[\u4E00-\u9FFF]/.test(text)) return "zh";
  if (/[\u0E00-\u0E7F]/.test(text)) return "th";
  return "en";
}

function disambiguateChineseDramaIdiomsForMt(raw: string): string {
  let s = cleanDramaAsrTypos(raw);
  const rules: Array<[RegExp, string]> = [
    [/陛下/g, "皇上"],
    [/臣妾是被冤枉的/g, "我是无辜被诬陷的"],
    [/臣妾冤枉(?:啊)?/g, "我是无辜被诬陷的"],
    [/奴才冤枉(?:啊)?/g, "我是无辜被诬陷的"],
    [/我是冤枉的/g, "我是无辜被诬陷的"],
    [/被冤枉的/g, "无辜被诬陷的"],
    [/冤枉/g, "无辜被诬陷"],
    [/臣妾|本宫|奴婢|微臣|本王|本座|哀家/g, "我"],
    [/大胆奴才/g, "可恶大胆的奴才"],
    [/狗奴才/g, "可恶的奴才"],
    [/放肆/g, "太没礼貌胆大了"],
    [/无理取闹/g, "胡闹找麻烦"],
    [/不知好歹/g, "分不清好坏"],
    [/岂有此理/g, "真是太过分了"],
    [/绝不轻饶/g, "绝对不会饶恕"],
    [/不轻饶/g, "不会饶恕"],
    [/还有什么话好说/g, "还有什么借口好说"],
    [/^罢了[，,。！!]?/g, "算了吧，"],
    [/成何体统/g, "这像什么样子"],
    [/御书房/g, "皇宫书房"],
    [/喧哗/g, "大声吵闹"],
    [/大事不好了/g, "出大事了"],
    [/吾皇万岁万岁万万岁/g, "祝皇上万寿无疆"],
    [/臣妾参见皇上/g, "我向皇上行礼"],
    [/微臣参见皇上/g, "臣下拜见皇上"],
    [/请皇上明察/g, "请皇上查明真相"],
    [/求皇上明察/g, "求皇上查明真相"],
    [/还不快跪下/g, "还不赶紧跪下"],
    [/休想狡辩/g, "不要再狡辩了"],
    [/休怪我不客气/g, "别怪我不客气"],
  ];
  for (const [pattern, replacement] of rules) {
    s = s.replace(pattern, replacement);
  }
  return s;
}

function polishKhmerDramaTranslation(raw: string): string {
  let s = raw
    .replace(/\u200B/g, "")
    .replace(/ប្រពន្ធចុងរបស់ខ្ញុំ/g, "ទូលបង្គំ")
    .replace(/បពិត្រព្រះគោតម(?:ដ៏ចម្រើន|ដ៏ចំរើន)?/g, "បពិត្រព្រះអង្គ")
    .replace(/បពិត្រព្រះអង្គ(?:ដ៏ចម្រើន|ដ៏ចំរើន)/g, "បពិត្រព្រះអង្គ")
    .replace(/កុំមានហេតុផលនៅទីនេះ/g, "កុំមករករឿងគ្មានហេតុផលនៅទីនេះ")
    .replace(/អ្នកបម្រើដ៏ក្លាហាន|ទាសករអួតអាង|ទាសករដ៏ទុច្ចរិត/g, "អាជនគឃ្លើន")
    .replace(/ទាសករទុច្ចរិត/g, "អាជនថ្លើមធំ")
    .replace(/ទាសករដ៏ល្ងង់ខ្លៅ/g, "ជនថ្លើមធំ")
    .replace(/ការសិក្សារបស់អធិរាជ|បន្ទប់សិក្សាព្រះមហាក្សត្រ|បណ្ណាល័យព្រះរាជវាំង|បន្ទប់សៀវភៅព្រះរាជវាំង|វាំងសិក្សា|ការសិក្សាវាំង/g, "ព្រះរាជដំណាក់")
    .replace(/សម្ដេចព្រះបរមរតនកោដ្ឋ/g, "ព្រះមហាក្សត្រ")
    .replace(
      /ព្រះករុណាខ្ញុំពិតជាខុសមែន\s*ហើយខ្ញុំមិនមានកំហុសទេ/g,
      "ព្រះករុណា ទូលបង្គំត្រូវគេមួលបង្កាច់ ទូលបង្គំគ្មានកំហុសទេ"
    );
  s = s
    .replace(/[，、]/g, ", ")
    .replace(/[。]/g, "។ ")
    .replace(/[！]/g, "!")
    .replace(/[？]/g, "?")
    .replace(/[：]/g, "៖ ")
    .replace(/\s+([។ៗ៖!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
  return s;
}

function cleanTranslatedOutput(raw: string, targetLang: string): string {
  let text = String(raw || "").replace(/\u200B/g, "").trim();
  if (!text) return "";
  if (targetLang === "km") {
    text = polishKhmerDramaTranslation(text);
  } else {
    text = text.replace(/\s{2,}/g, " ").trim();
  }
  return text;
}

function parseClients5BatchResponse(json: unknown, expectedCount: number): string[] | null {
  if (!Array.isArray(json)) return null;
  if (
    expectedCount === 1 &&
    json.length >= 1 &&
    typeof json[0] === "string" &&
    (json.length === 1 || (json.length === 2 && /^[a-z]{2}(?:-[A-Z]{2})?$/i.test(String(json[1]))))
  ) {
    return [json[0].trim()];
  }
  if (json.length !== expectedCount) return null;
  const results: string[] = [];
  for (const item of json) {
    if (typeof item === "string") {
      results.push(item.trim());
    } else if (Array.isArray(item) && typeof item[0] === "string") {
      results.push(item[0].trim());
    } else {
      return null;
    }
  }
  return results;
}

function prepareTextForTranslation(raw: string, targetLang: string): string {
  let clean = raw.trim();
  if (!clean) return "";
  if (targetLang === "km" && /[\u4E00-\u9FFF]/.test(clean)) {
    clean = disambiguateChineseDramaIdiomsForMt(clean);
  }
  if (/[.!?。！？។]$/.test(clean)) return clean;
  if (/[\u4E00-\u9FFF\u3040-\u30FF]/.test(clean)) return `${clean}。`;
  if (/[\u1780-\u17FF]/.test(clean)) return `${clean}។`;
  return `${clean}.`;
}

function isTranslationMissingTargetScript(
  original: string,
  translated: string,
  targetLang: string
): boolean {
  if (!translated.trim()) return true;
  if (targetLang === "km") {
    const hasWordChars = /[A-Za-z\u4E00-\u9FFF\u0E00-\u0E7F\u3040-\u30FF\uAC00-\uD7AF]/.test(original);
    const hasKhmer = /[\u1780-\u17FF]/.test(translated);
    return hasWordChars && !hasKhmer;
  }
  return false;
}

async function translateBatchViaClients5(
  texts: string[],
  srcCode: string,
  dstCode: string
): Promise<string[] | null> {
  if (texts.length === 0) return [];
  const url = `https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=${encodeURIComponent(
    srcCode
  )}&tl=${encodeURIComponent(dstCode)}`;
  const prepared = texts.map((t) => prepareTextForTranslation(t, dstCode));
  const body = prepared.map((q) => `q=${encodeURIComponent(q)}`).join("&");
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
        "User-Agent": BROWSER_UA,
      },
      body,
      signal: AbortSignal.timeout(9000),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const parsed = parseClients5BatchResponse(json, texts.length);
    if (!parsed) return null;
    return parsed.map((line, i) => cleanTranslatedOutput(line, dstCode) || texts[i]);
  } catch {
    return null;
  }
}

async function translateSingleViaGtx(
  clean: string,
  srcCode: string,
  dstCode: string
): Promise<string | null> {
  try {
    const prepared = prepareTextForTranslation(clean, dstCode);
    const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=${encodeURIComponent(
      srcCode
    )}&tl=${encodeURIComponent(dstCode)}&dt=t&q=${encodeURIComponent(prepared.slice(0, 1800))}`;
    const res = await fetch(url, {
      headers: { "User-Agent": BROWSER_UA },
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) return null;
    const json = (await res.json()) as unknown[];
    if (!Array.isArray(json) || !Array.isArray(json[0])) return null;
    const parts = (json[0] as unknown[])
      .map((row) => (Array.isArray(row) && typeof row[0] === "string" ? row[0] : ""))
      .join("");
    const cleaned = cleanTranslatedOutput(parts, dstCode);
    return cleaned || null;
  } catch {
    return null;
  }
}

async function translateSingleViaMyMemory(
  clean: string,
  effectiveSrc: string,
  targetLang: string
): Promise<string | null> {
  try {
    const srcPair = mapMyMemoryLang(effectiveSrc);
    const dstPair = mapMyMemoryLang(targetLang);
    if (srcPair === dstPair) return clean;
    const url = `https://api.mymemory.translated.net/get?q=${encodeURIComponent(
      clean.slice(0, 480)
    )}&langpair=${encodeURIComponent(`${srcPair}|${dstPair}`)}`;
    const res = await fetch(url, { signal: AbortSignal.timeout(8000) });
    if (!res.ok) return null;
    const json = (await res.json()) as {
      responseData?: { translatedText?: string };
    };
    const translated = String(json?.responseData?.translatedText || "").trim();
    if (!translated || /MYMEMORY WARNING/i.test(translated)) return null;
    return cleanTranslatedOutput(translated, targetLang);
  } catch {
    return null;
  }
}

function storeTranslationCache(cacheKey: string, value: string): void {
  if (!value) return;
  if (translationCache.size > 2000) {
    const first = translationCache.keys().next().value;
    if (first) translationCache.delete(first);
  }
  translationCache.set(cacheKey, value);
}

export async function translateSingleKeyless(
  text: string,
  sourceLang: string,
  targetLang: string
): Promise<string> {
  const clean = text.trim();
  if (!clean) return "";
  const scriptHint = detectTextLanguageHint(clean);
  const effectiveSrc =
    sourceLang === "auto" || scriptHint !== "en" ? scriptHint : sourceLang;
  if (effectiveSrc === targetLang) return clean;

  const srcGoogle = mapGoogleLangCode(effectiveSrc);
  const dstGoogle = mapGoogleLangCode(targetLang);
  const cacheKey = `mt|${srcGoogle}|${dstGoogle}|${clean}`;
  const cached = translationCache.get(cacheKey);
  if (cached) return cached;

  const viaClients5 = await translateBatchViaClients5([clean], srcGoogle, dstGoogle);
  if (
    viaClients5?.[0] &&
    !isTranslationMissingTargetScript(clean, viaClients5[0], targetLang)
  ) {
    storeTranslationCache(cacheKey, viaClients5[0]);
    return viaClients5[0];
  }

  const viaGtx = await translateSingleViaGtx(clean, srcGoogle, dstGoogle);
  if (viaGtx && !isTranslationMissingTargetScript(clean, viaGtx, targetLang)) {
    storeTranslationCache(cacheKey, viaGtx);
    return viaGtx;
  }

  const viaMm = await translateSingleViaMyMemory(clean, effectiveSrc, targetLang);
  if (viaMm && !isTranslationMissingTargetScript(clean, viaMm, targetLang)) {
    storeTranslationCache(cacheKey, viaMm);
    return viaMm;
  }

  return viaClients5?.[0] || viaGtx || viaMm || clean;
}

export async function translateLinesKeylessBatch(
  items: Array<{ id: string; text: string }>,
  sourceLang = "auto",
  targetLang = "km"
): Promise<Map<string, string>> {
  const out = new Map<string, string>();
  if (items.length === 0) return out;

  const dstGoogle = mapGoogleLangCode(targetLang);
  const pending: Array<{ id: string; text: string; srcGoogle: string; cacheKey: string }> = [];

  for (const item of items) {
    const clean = item.text.trim();
    if (!clean) {
      out.set(item.id, "");
      continue;
    }
    const scriptHint = detectTextLanguageHint(clean);
    const hint = sourceLang === "auto" || scriptHint !== "en" ? scriptHint : sourceLang;
    if (hint === targetLang) {
      out.set(item.id, clean);
      continue;
    }
    const srcGoogle = mapGoogleLangCode(hint);
    const cacheKey = `mt|${srcGoogle}|${dstGoogle}|${clean}`;
    const cached = translationCache.get(cacheKey);
    if (cached) {
      out.set(item.id, cached);
      continue;
    }
    pending.push({ id: item.id, text: clean, srcGoogle, cacheKey });
  }

  if (pending.length === 0) return out;

  const BATCH_SIZE = 14;
  const fallbackSingles: typeof pending = [];

  const bySrc = new Map<string, typeof pending>();
  for (const entry of pending) {
    const list = bySrc.get(entry.srcGoogle) || [];
    list.push(entry);
    bySrc.set(entry.srcGoogle, list);
  }

  for (const [srcForBatch, group] of bySrc.entries()) {
    for (let i = 0; i < group.length; i += BATCH_SIZE) {
      const slice = group.slice(i, i + BATCH_SIZE);
      const translatedSlice = await translateBatchViaClients5(
        slice.map((s) => s.text),
        srcForBatch,
        dstGoogle
      );
      if (translatedSlice && translatedSlice.length === slice.length) {
        for (let j = 0; j < slice.length; j++) {
          const candidate = translatedSlice[j] || "";
          if (isTranslationMissingTargetScript(slice[j].text, candidate, targetLang)) {
            fallbackSingles.push(slice[j]);
          } else {
            out.set(slice[j].id, candidate);
            storeTranslationCache(slice[j].cacheKey, candidate);
          }
        }
      } else {
        fallbackSingles.push(...slice);
      }
    }
  }

  if (fallbackSingles.length > 0) {
    let cursor = 0;
    const workers = Math.min(5, fallbackSingles.length);
    await Promise.all(
      Array.from({ length: workers }, async () => {
        while (cursor < fallbackSingles.length) {
          const entry = fallbackSingles[cursor++];
          const translated = await translateSingleKeyless(
            entry.text,
            sourceLang,
            targetLang
          );
          out.set(entry.id, translated);
        }
      })
    );
  }

  return out;
}

export async function translateLinesWithSmartContext(params: {
  items: Array<{
    id: string;
    text: string;
    speakerName?: string;
    speakerGender?: string;
  }>;
  sourceLang?: string;
  targetLang?: string;
  dramaGenre?: string;
  preferGemini?: boolean;
}): Promise<{
  translations: Map<string, { translatedText: string; correctedSourceText?: string; emotion?: string }>;
  engineUsed: string;
}> {
  const {
    items,
    sourceLang = "auto",
    targetLang = "km",
    dramaGenre = "general",
    preferGemini = true,
  } = params;

  const result = new Map<
    string,
    { translatedText: string; correctedSourceText?: string; emotion?: string }
  >();
  if (items.length === 0) return { translations: result, engineUsed: "none" };

  const cleanedItems = items.map((it) => {
    const corrected = cleanDramaAsrTypos(it.text);
    return { ...it, text: corrected || it.text, rawText: it.text };
  });

  const ai = preferGemini ? getGeminiClient() : null;
  if (ai && Date.now() >= geminiTextCooldownUntil) {
    const targetName =
      targetLang === "km"
        ? "Cambodian Khmer"
        : targetLang === "en"
        ? "English"
        : targetLang === "zh"
        ? "Simplified Chinese"
        : targetLang;

    const genreNote =
      dramaGenre === "palace"
        ? "Historical Chinese palace drama style (use natural Khmer court/drama terms like ព្រះអង្គ, ម្ចាស់ក្សត្រី, ទូលបង្គំ, មេទ័ព where fitting)."
        : dramaGenre === "wuxia"
        ? "Chinese wuxia/martial arts drama style (use natural Khmer martial drama terms like លោកគ្រូ, សិស្សប្អូន, ពិភពគុន)."
        : dramaGenre === "modern"
        ? "Modern conversational style (use natural contemporary spoken phrasing)."
        : "Accurate, natural spoken phrasing faithful to the full context of every line.";

    const systemInstruction = `You are an expert subtitle & dialogue translator.
Translate EVERY item in the input JSON array accurately into fluent, natural ${targetName}.
${genreNote}
Rules:
1. Keep every single "id" intact — never skip, merge, or drop any phrase.
2. Fix any minor ASR homophone typos in "text" only if clearly wrong from context, returning it in "src", and translate the true intended meaning accurately into "tr" (e.g. Chinese 冤枉 means falsely accused / wronged, NOT guilty).
3. Never leave source language text untranslated in "tr" unless target language matches source.
4. Classify "m" emotion as one of: natural, happy_laugh, sad_tearful, crying_sobbing, angry_intense, surprised_gasp, whisper_secret, empathetic_comfort.`;

    const responseSchema = {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          src: { type: Type.STRING },
          tr: { type: Type.STRING },
          m: { type: Type.STRING },
        },
        required: ["id", "tr"],
      },
    };

    const BATCH = 24;
    let geminiSucceeded = false;
    const remainingForMt: Array<{ id: string; text: string; rawText: string }> = [];

    for (let i = 0; i < cleanedItems.length; i += BATCH) {
      const slice = cleanedItems.slice(i, i + BATCH);
      const payload = JSON.stringify(
        slice.map((it) => ({
          id: it.id,
          speaker: it.speakerName || "",
          gender: it.speakerGender || "",
          text: it.text,
        }))
      );

      let sliceRows: Array<{ id?: string; src?: string; tr?: string; m?: string }> | null = null;
      for (const model of ["gemini-4-hydrogen", "gemini-3.1-flash-lite"] as const) {
        if (Date.now() < geminiTextCooldownUntil) break;
        try {
          const resp = await ai.models.generateContent({
            model,
            contents: payload,
            config: {
              httpOptions: { timeout: 14000 },
              systemInstruction,
              thinkingConfig: {
                thinkingLevel:
                  model === "gemini-3.1-flash-lite"
                    ? ThinkingLevel.MINIMAL
                    : ThinkingLevel.LOW,
              },
              responseMimeType: "application/json",
              responseSchema,
            },
          });
          const parsed = JSON.parse((resp.text || "[]").trim());
          if (Array.isArray(parsed) && parsed.length > 0) {
            sliceRows = parsed;
            geminiSucceeded = true;
            break;
          }
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (/503|UNAVAILABLE|429|RESOURCE_EXHAUSTED|high demand/i.test(msg)) {
            geminiTextCooldownUntil = Date.now() + 45 * 1000;
          }
        }
      }

      if (sliceRows) {
        const byId = new Map(sliceRows.map((r) => [String(r.id || ""), r]));
        for (const it of slice) {
          const row = byId.get(it.id);
          const tr = row?.tr ? cleanTranslatedOutput(String(row.tr), targetLang) : "";
          if (tr && !isTranslationMissingTargetScript(it.text, tr, targetLang)) {
            const bestSrc = row?.src && String(row.src).trim() ? String(row.src).trim() : it.text;
            result.set(it.id, {
              translatedText: tr,
              ...(bestSrc !== it.rawText ? { correctedSourceText: bestSrc } : {}),
              ...(row?.m ? { emotion: String(row.m).trim() } : {}),
            });
          } else {
            remainingForMt.push({ id: it.id, text: it.text, rawText: it.rawText });
          }
        }
      } else {
        remainingForMt.push(...slice.map((s) => ({ id: s.id, text: s.text, rawText: s.rawText })));
      }
    }

    if (remainingForMt.length > 0) {
      const mtMap = await translateLinesKeylessBatch(
        remainingForMt.map((m) => ({ id: m.id, text: m.text })),
        sourceLang,
        targetLang
      );
      for (const it of remainingForMt) {
        result.set(it.id, {
          translatedText: mtMap.get(it.id) || it.text,
          ...(it.text !== it.rawText ? { correctedSourceText: it.text } : {}),
        });
      }
    }

    if (geminiSucceeded) {
      return {
        translations: result,
        engineUsed: remainingForMt.length > 0 ? "gemini+kiri-mt" : "gemini-context",
      };
    }
  }

  const mtMap = await translateLinesKeylessBatch(
    cleanedItems.map((it) => ({ id: it.id, text: it.text })),
    sourceLang,
    targetLang
  );
  for (const it of cleanedItems) {
    result.set(it.id, {
      translatedText: mtMap.get(it.id) || it.text,
      ...(it.text !== it.rawText ? { correctedSourceText: it.text } : {}),
    });
  }
  return { translations: result, engineUsed: "kiri-mt-keyless" };
}

const DETECTABLE_LANG_CANDIDATES: Array<{
  token: string;
  mapped: Exclude<SttLanguage, "auto">;
}> = [
  { token: "<|zh|>", mapped: "zh" },
  { token: "<|yue|>", mapped: "zh" },
  { token: "<|en|>", mapped: "en" },
  { token: "<|km|>", mapped: "km" },
  { token: "<|th|>", mapped: "th" },
  { token: "<|vi|>", mapped: "vi" },
  { token: "<|ja|>", mapped: "ja" },
  { token: "<|ko|>", mapped: "ko" },
];

async function detectSpokenLanguageWithWhisper(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  transcriber: any,
  pcm: Float32Array,
  windows: RawVadWindow[]
): Promise<Exclude<SttLanguage, "auto">> {
  try {
    const langToId = transcriber?.model?.generation_config?.lang_to_id as
      | Record<string, number>
      | undefined;
    if (!langToId || !transcriber?.processor || !transcriber?.model?.forward) {
      return "zh";
    }

    const sorted = [...windows].sort((a, b) => b.rms - a.rms);
    const maxSamples = 16000 * 12;
    const probeChunks: Float32Array[] = [];
    let gathered = 0;
    for (const w of sorted) {
      if (gathered >= maxSamples) break;
      const s = Math.max(0, Math.floor(w.startSec * 16000));
      const e = Math.min(pcm.length, Math.floor(w.endSec * 16000));
      if (e - s < 3200) continue;
      const take = Math.min(e - s, maxSamples - gathered);
      probeChunks.push(pcm.subarray(s, s + take));
      gathered += take;
    }
    if (gathered < 3200) return "zh";

    const probePcm = new Float32Array(gathered);
    let offset = 0;
    for (const ch of probeChunks) {
      probePcm.set(ch, offset);
      offset += ch.length;
    }

    const inputs = await transcriber.processor(probePcm);
    const startId = BigInt(
      transcriber.model.generation_config?.decoder_start_token_id ?? 50258
    );
    const decoderInputIds = new Tensor("int64", BigInt64Array.from([startId]), [1, 1]);

    const out = (await runWithWhisperMutex(() =>
      transcriber.model.forward({
        input_features: inputs.input_features,
        decoder_input_ids: decoderInputIds,
      })
    )) as { logits?: { data?: Float32Array | number[] } } | null;
    const logits = out?.logits?.data;
    if (!logits) return "zh";

    let bestLang: Exclude<SttLanguage, "auto"> = "zh";
    let bestScore = -Infinity;
    for (const cand of DETECTABLE_LANG_CANDIDATES) {
      const tid = langToId[cand.token];
      if (typeof tid !== "number" || tid >= logits.length) continue;
      const score = Number(logits[tid]);
      if (Number.isFinite(score) && score > bestScore) {
        bestScore = score;
        bestLang = cand.mapped;
      }
    }
    return bestLang;
  } catch {
    return "zh";
  }
}

async function transcribeWindowsBatchWithGeminiAudio(params: {
  ai: GoogleGenAI;
  pcm: Float32Array;
  windows: RawVadWindow[];
  language: SttLanguage;
  translateTo: SttTranslateTarget;
  dramaGenre: string;
  signal?: AbortSignal;
}): Promise<{
  model: string;
  items: Map<number, { text: string; translatedText?: string; emotion?: string }>;
} | null> {
  const { ai, pcm, windows, language, translateTo, dramaGenre, signal } = params;
  if (windows.length === 0) return null;

  const clipParts: Array<Record<string, unknown>> = [];
  for (let idx = 0; idx < windows.length; idx++) {
    const w = windows[idx];
    const s = Math.max(0, Math.floor(Math.max(0, w.startSec - 0.08) * 16000));
    const e = Math.min(pcm.length, Math.ceil((w.endSec + 0.08) * 16000));
    if (e - s < 2400) continue;
    const wav = encodeFloat32PcmToWavBuffer(pcm.subarray(s, e), 16000);
    clipParts.push({ text: `Clip ${idx + 1}:` });
    clipParts.push({ inlineData: { mimeType: "audio/wav", data: wav.toString("base64") } });
  }
  if (clipParts.length === 0) return null;

  const langHint =
    language !== "auto" && LANG_ENGLISH_NAMES[language]
      ? `The spoken language is ${LANG_ENGLISH_NAMES[language]}.`
      : "Detect each clip's spoken language accurately.";

  // Path 1: gemini-3.5-transcribe (pure ASR model: batch clips into 1 request to respect 3 RPM / 25 RPD quota)
  if (Date.now() >= geminiAudioCooldownUntil) {
    try {
      const parts = [
        ...clipParts,
        {
          text: `${langHint} Transcribe all ${windows.length} audio clips verbatim in the exact original script spoken. Output one line per clip formatted strictly as:\n[1] verbatim text\n[2] verbatim text\n...up to [${windows.length}]. Leave empty after [N] if silent.`,
        },
      ];
      const res = await ai.models.generateContent({
        model: "gemini-3.5-transcribe",
        contents: { parts: parts as never },
        config: {
          httpOptions: { timeout: 24000 },
          ...(signal ? { abortSignal: signal } : {}),
        },
      });

      const respParts = (res.candidates?.[0]?.content?.parts || []) as Array<{
        text?: string;
        audioTranscription?: { text?: string };
      }>;
      const partTexts = respParts
        .map((p) => String(p.audioTranscription?.text || p.text || "").trim())
        .filter(Boolean);
      const raw = (partTexts.join("\n") || res.text || "").trim();

      const parsed = new Map<number, { text: string }>();
      // Case A: Explicit [1] ... [2] ... tags
      const regex = /\[(\d+)\]\s*([^\n\r]*)/g;
      let match: RegExpExecArray | null;
      while ((match = regex.exec(raw)) !== null) {
        const clipNum = Number(match[1]) - 1;
        const clean = cleanWhisperTranscriptText(match[2] || "");
        if (clipNum >= 0 && clipNum < windows.length && clean) {
          parsed.set(clipNum, { text: clean });
        }
      }

      // Case B: gemini-3.5-transcribe returned 1 part per audio clip
      if (parsed.size === 0 && partTexts.length === windows.length) {
        partTexts.forEach((pt, idx) => {
          const clean = cleanWhisperTranscriptText(pt);
          if (clean) parsed.set(idx, { text: clean });
        });
      }

      // Case C: Single clip or concatenated pure verbatim output -> sentence alignment to VAD windows
      if (parsed.size === 0 && raw) {
        if (windows.length === 1) {
          const clean = cleanWhisperTranscriptText(raw);
          if (clean) parsed.set(0, { text: clean });
        } else {
          const sentences = raw
            .split(/(?<=[。！？!?។\n])\s*/)
            .map((s) => cleanWhisperTranscriptText(s))
            .filter(Boolean);
          if (sentences.length === windows.length) {
            sentences.forEach((sent, idx) => parsed.set(idx, { text: sent }));
          } else if (sentences.length > windows.length) {
            const totalDur = Math.max(
              0.5,
              windows.reduce((acc, w) => acc + Math.max(0.2, w.endSec - w.startSec), 0)
            );
            let sentIdx = 0;
            for (let wIdx = 0; wIdx < windows.length && sentIdx < sentences.length; wIdx++) {
              const remainingWindows = windows.length - wIdx;
              const remainingSents = sentences.length - sentIdx;
              if (remainingWindows === 1) {
                parsed.set(wIdx, { text: sentences.slice(sentIdx).join(" ") });
                sentIdx = sentences.length;
              } else {
                const winShare = Math.max(0.2, windows[wIdx].endSec - windows[wIdx].startSec) / totalDur;
                const take = Math.min(
                  remainingSents - (remainingWindows - 1),
                  Math.max(1, Math.round(winShare * sentences.length))
                );
                parsed.set(wIdx, { text: sentences.slice(sentIdx, sentIdx + take).join(" ") });
                sentIdx += take;
              }
            }
          } else if (sentences.length > 0 && sentences.length < windows.length) {
            // If gemini-3.5-transcribe merged two adjacent VAD windows with a comma, try clause splitting
            const clauses = raw
              .split(/(?<=[。！？!?។\n，,])\s*/)
              .map((s) => cleanWhisperTranscriptText(s))
              .filter(Boolean);
            const usePool =
              clauses.length >= sentences.length && clauses.length <= windows.length
                ? clauses
                : sentences;
            // Distribute clauses/sentences across matching windows by proportional char/duration ratio when merged
            if (usePool.length === windows.length) {
              usePool.forEach((sent, idx) => parsed.set(idx, { text: sent }));
            } else {
              let wCursor = 0;
              for (let sIdx = 0; sIdx < sentences.length && wCursor < windows.length; sIdx++) {
                const sText = sentences[sIdx];
                const subClauses = sText
                  .split(/(?<=[，,])\s*/)
                  .map((c) => c.trim())
                  .filter(Boolean);
                const wDur = Math.max(0.2, windows[wCursor].endSec - windows[wCursor].startSec);
                const estChars = Math.max(4, Math.round(wDur * 6.5));
                if (
                  subClauses.length >= 2 &&
                  sText.length > estChars * 1.6 &&
                  wCursor + 1 < windows.length
                ) {
                  parsed.set(wCursor, { text: subClauses[0] });
                  parsed.set(wCursor + 1, { text: subClauses.slice(1).join(" ") });
                  wCursor += 2;
                } else {
                  parsed.set(wCursor, { text: sText });
                  wCursor += 1;
                }
              }
            }
          }
        }
      }

      if (parsed.size > 0) {
        return { model: "kiri-gemini-3.5-transcribe", items: parsed };
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (/403|API_KEY_INVALID|PERMISSION_DENIED/i.test(msg)) {
        geminiAudioCooldownUntil = Date.now() + 10 * 60 * 1000;
      } else if (/429|RESOURCE_EXHAUSTED/i.test(msg)) {
        geminiAudioCooldownUntil = Date.now() + 5 * 60 * 1000;
      } else if (/503|UNAVAILABLE/i.test(msg)) {
        geminiAudioCooldownUntil = Date.now() + 45 * 1000;
      }
    }
  }

  // Path 2: gemini-3.1-flash-lite / gemini-4-hydrogen multimodal audio (JSON array with verbatim + translation)
  if (Date.now() >= geminiTextCooldownUntil) {
    const targetName =
      translateTo === "km"
        ? "fluent natural Cambodian Khmer"
        : translateTo === "en"
        ? "English"
        : translateTo === "zh"
        ? "Simplified Chinese"
        : "";
    const trInstruction = targetName
      ? `Also accurately translate every clip into ${targetName} (${dramaGenre} style) in "tr" and classify emotion "m".`
      : `Also classify emotion "m".`;
    const parts = [
      ...clipParts,
      {
        text: `${langHint} Transcribe all ${windows.length} clips verbatim into "src" using original script (idx 1..${windows.length}). ${trInstruction}`,
      },
    ];
    for (const model of ["gemini-3.1-flash-lite", "gemini-4-hydrogen"] as const) {
      if (Date.now() < geminiTextCooldownUntil) break;
      try {
        const res = await ai.models.generateContent({
          model,
          contents: { parts: parts as never },
          config: {
            httpOptions: { timeout: 20000 },
            ...(signal ? { abortSignal: signal } : {}),
            thinkingConfig: {
              thinkingLevel:
                model === "gemini-3.1-flash-lite" ? ThinkingLevel.MINIMAL : ThinkingLevel.LOW,
            },
            responseMimeType: "application/json",
            responseSchema: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  idx: { type: Type.INTEGER },
                  src: { type: Type.STRING },
                  tr: { type: Type.STRING },
                  m: { type: Type.STRING },
                },
                required: ["idx", "src"],
              },
            },
          },
        });
        const rows = JSON.parse((res.text || "[]").trim()) as Array<{
          idx?: number;
          src?: string;
          tr?: string;
          m?: string;
        }>;
        if (Array.isArray(rows) && rows.length > 0) {
          const parsed = new Map<
            number,
            { text: string; translatedText?: string; emotion?: string }
          >();
          for (const r of rows) {
            const clipNum = Number(r.idx) - 1;
            const clean = cleanWhisperTranscriptText(String(r.src || ""));
            if (clipNum >= 0 && clipNum < windows.length && clean) {
              const tr =
                translateTo !== "none" && r.tr
                  ? cleanTranslatedOutput(String(r.tr), translateTo)
                  : undefined;
              parsed.set(clipNum, {
                text: clean,
                ...(tr && !isTranslationMissingTargetScript(clean, tr, translateTo)
                  ? { translatedText: tr }
                  : {}),
                ...(r.m ? { emotion: String(r.m).trim() } : {}),
              });
            }
          }
          if (parsed.size > 0) {
            return { model: `kiri-${model}`, items: parsed };
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (/503|UNAVAILABLE|429|RESOURCE_EXHAUSTED|high demand/i.test(msg)) {
          geminiTextCooldownUntil = Date.now() + 45 * 1000;
        }
      }
    }
  }

  return null;
}

export async function transcribeAudioKeyless(params: {
  pcm: Float32Array;
  durationSec: number;
  offsetSec?: number;
  language?: SttLanguage;
  modelMode?: SttModelMode;
  diarize?: boolean;
  dramaNaming?: boolean;
  dramaGenre?: string;
  translateTo?: SttTranslateTarget;
  maxWordsPerLine?: number;
  preferGeminiAudio?: boolean;
  waveformPeaks?: number[];
  peaksPerSec?: number;
  signal?: AbortSignal;
  onSegment?: (seg: SttSegment) => void;
}): Promise<SttTranscriptionResult> {
  const {
    pcm,
    durationSec,
    offsetSec = 0,
    language = "auto",
    modelMode = "balanced",
    diarize = true,
    dramaNaming = false,
    dramaGenre = "general",
    translateTo = "none",
    maxWordsPerLine = 0,
    preferGeminiAudio = true,
    waveformPeaks = computeWaveformPeaksFromPcm(pcm, 16000, 35),
    peaksPerSec = 35,
    signal,
    onSegment,
  } = params;

  const windows = detectVadWindows(pcm, 16000);
  let effectiveModelId = resolveWhisperModelId(language, modelMode);
  if (windows.length === 0) {
    return {
      segments: [],
      speakers: [],
      durationSec,
      modelUsed: effectiveModelId,
      languageUsed: language,
      waveformPeaks,
      peaksPerSec,
    };
  }

  const ai = preferGeminiAudio && modelMode !== "fast" ? getGeminiClient() : null;
  let effectiveLang: string = language;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let whisperBasePipe: any = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let whisperKhmerPipe: any = null;

  const ensureWhisperForLang = async (targetLang: SttLanguage) => {
    // Only load dedicated Khmer whisper-small model if explicitly requested ("khmer" or language="km");
    // during "auto" fallback, stay on lightweight whisper-base/tiny to avoid multi-hundred-MB download stalls
    if (language === "km" || modelMode === "khmer") {
      if (!whisperKhmerPipe) {
        const kmId = resolveWhisperModelId("km", "khmer");
        whisperKhmerPipe = await getWhisperPipeline(kmId);
      }
      return {
        pipe: whisperKhmerPipe,
        isKhmerModel: true,
        modelId: resolveWhisperModelId("km", "khmer"),
      };
    }
    if (!whisperBasePipe) {
      const baseId = resolveWhisperModelId(
        targetLang === "km" ? "en" : targetLang,
        modelMode === "accurate" ? "balanced" : modelMode
      );
      whisperBasePipe = await getWhisperPipeline(baseId);
    }
    return {
      pipe: whisperBasePipe,
      isKhmerModel: false,
      modelId: resolveWhisperModelId(
        targetLang === "km" ? "en" : targetLang,
        modelMode === "accurate" ? "balanced" : modelMode
      ),
    };
  };

  const { assignments, speakers } = clusterSpeakersFromWindows(windows, diarize, dramaNaming);
  const segments: SttSegment[] = [];
  const batchStamp = Date.now();
  let geminiBatchModel = "";
  let usedWhisperCount = 0;

  let detectedClipLang: Exclude<SttLanguage, "auto"> | null =
    language !== "auto" ? language : null;

  const transcribeWindowWithWhisper = async (win: RawVadWindow) => {
    const sIdx = Math.max(0, Math.floor(Math.max(0, win.startSec - 0.06) * 16000));
    const eIdx = Math.min(pcm.length, Math.ceil((win.endSec + 0.06) * 16000));
    if (eIdx - sIdx < 2400) return [];

    if (!detectedClipLang && modelMode !== "khmer") {
      const baseInfo = await ensureWhisperForLang("en");
      detectedClipLang = await detectSpokenLanguageWithWhisper(baseInfo.pipe, pcm, windows);
      if (effectiveLang === "auto") effectiveLang = detectedClipLang;
    }

    const winLang: Exclude<SttLanguage, "auto"> =
      detectedClipLang || (language === "auto" ? "zh" : language);

    const { pipe, isKhmerModel, modelId } = await ensureWhisperForLang(winLang);
    effectiveModelId = modelId;

    const whisperOpts: Record<string, unknown> = {
      return_timestamps: true,
      task: "transcribe",
      condition_on_prev_tokens: true,
      no_repeat_ngram_size: 4,
      repetition_penalty: 1.04,
    };
    if (!isKhmerModel) {
      // Always pass explicit language to @huggingface/transformers so it never defaults to English
      whisperOpts.language = winLang === "km" ? "khmer" : winLang;
    }

    const slice = pcm.subarray(sIdx, eIdx);
    const result = await runWithWhisperMutex(async () => {
      if (signal?.aborted) return null;
      return pipe(slice, whisperOpts);
    });
    if (!result || signal?.aborted) return [];
    usedWhisperCount++;

    const rawChunks: Array<{ timestamp?: [number, number | null]; text?: string }> =
      Array.isArray(result?.chunks) && result.chunks.length > 0
        ? result.chunks
        : [{ timestamp: [0, win.endSec - win.startSec], text: String(result?.text || "") }];

    const lines: Array<{ startSec: number; endSec: number; text: string }> = [];
    for (const ch of rawChunks) {
      const text = cleanWhisperTranscriptText(String(ch.text || ""));
      if (!text) continue;
      const relStart = Number(ch.timestamp?.[0] ?? 0) || 0;
      const rawRelEnd = ch.timestamp?.[1];
      const relEnd =
        typeof rawRelEnd === "number" && rawRelEnd > relStart
          ? rawRelEnd
          : win.endSec - win.startSec;

      const absStart = Number((offsetSec + win.startSec + relStart).toFixed(2));
      const absEnd = Number(
        Math.max(absStart + 0.3, offsetSec + Math.min(win.endSec, win.startSec + relEnd)).toFixed(2)
      );
      lines.push(...splitTextByWordsLimit(text, absStart, absEnd, maxWordsPerLine));
    }
    return lines;
  };

  // Process windows in ordered micro-batches (up to 10 clips per Gemini audio request, or Whisper fallback)
  const batchWidth = 10;
  for (let start = 0; start < windows.length; start += batchWidth) {
    if (signal?.aborted) break;
    const end = Math.min(windows.length, start + batchWidth);
    const sliceWindows = windows.slice(start, end);

    const geminiBatch = ai
      ? await transcribeWindowsBatchWithGeminiAudio({
          ai,
          pcm,
          windows: sliceWindows,
          language,
          translateTo,
          dramaGenre,
          signal,
        })
      : null;

    if (geminiBatch) {
      geminiBatchModel = geminiBatch.model;
    }

    const batchEntries: Array<{
      id: string;
      startSec: number;
      endSec: number;
      text: string;
      spk: SttSpeakerInfo;
      preTranslated?: string;
      emotion?: string;
    }> = [];

    for (let k = 0; k < sliceWindows.length; k++) {
      if (signal?.aborted) break;
      const winIdx = start + k;
      const win = sliceWindows[k];
      const spk = assignments[winIdx];
      const gemItem = geminiBatch?.items.get(k);

      if (gemItem && gemItem.text) {
        if (effectiveLang === "auto") {
          effectiveLang = detectTextLanguageHint(gemItem.text);
        }
        const absStart = Number((offsetSec + win.startSec).toFixed(2));
        const absEnd = Number(Math.max(absStart + 0.3, offsetSec + win.endSec).toFixed(2));
        const subs = splitTextByWordsLimit(gemItem.text, absStart, absEnd, maxWordsPerLine);
        for (const sub of subs) {
          const segId = `stt_${batchStamp}_${segments.length + batchEntries.length}`;
          batchEntries.push({
            id: segId,
            startSec: sub.startSec,
            endSec: sub.endSec,
            text: sub.text,
            spk,
            ...(subs.length === 1 && gemItem.translatedText
              ? { preTranslated: gemItem.translatedText }
              : {}),
            ...(gemItem.emotion ? { emotion: gemItem.emotion } : {}),
          });
        }
      } else {
        const wLines = await transcribeWindowWithWhisper(win);
        for (const sub of wLines) {
          const segId = `stt_${batchStamp}_${segments.length + batchEntries.length}`;
          batchEntries.push({
            id: segId,
            startSec: sub.startSec,
            endSec: sub.endSec,
            text: sub.text,
            spk,
          });
        }
      }
    }

    if (batchEntries.length === 0 || signal?.aborted) continue;

    const needTranslate =
      translateTo && translateTo !== "none"
        ? batchEntries.filter((e) => !e.preTranslated)
        : [];

    let smartTranslations: Map<
      string,
      { translatedText: string; correctedSourceText?: string; emotion?: string }
    > | null = null;

    if (needTranslate.length > 0) {
      const trRes = await translateLinesWithSmartContext({
        items: needTranslate.map((l) => ({
          id: l.id,
          text: l.text,
          speakerName: l.spk.name,
          speakerGender: l.spk.gender,
        })),
        sourceLang: language === "auto" ? "auto" : effectiveLang,
        targetLang: translateTo,
        dramaGenre,
        preferGemini: Boolean(ai),
      });
      smartTranslations = trRes.translations;
    }

    for (const entry of batchEntries) {
      const tr = smartTranslations?.get(entry.id);
      const finalTranslated = entry.preTranslated || tr?.translatedText;
      const finalEmotion = entry.emotion || tr?.emotion;
      const seg: SttSegment = {
        id: entry.id,
        startSec: entry.startSec,
        endSec: entry.endSec,
        speakerId: entry.spk.id,
        speakerName: entry.spk.name,
        speakerColor: entry.spk.color,
        speakerGender: entry.spk.gender,
        speakerAgeGroup: entry.spk.ageGroup,
        text: tr?.correctedSourceText || entry.text,
        ...(finalTranslated ? { translatedText: finalTranslated } : {}),
        ...(finalEmotion ? { emotion: finalEmotion } : {}),
      };
      const prevSeg = segments[segments.length - 1];
      const canMergeTurn =
        (!maxWordsPerLine || maxWordsPerLine <= 0) &&
        prevSeg &&
        prevSeg.speakerId === seg.speakerId &&
        seg.startSec - prevSeg.endSec <= 1.65 &&
        seg.endSec - prevSeg.startSec <= 14.0;
      if (canMergeTurn) {
        prevSeg.endSec = Number(Math.max(prevSeg.endSec, seg.endSec).toFixed(2));
        prevSeg.text = `${prevSeg.text} ${seg.text}`.trim();
        if (seg.translatedText) {
          prevSeg.translatedText = prevSeg.translatedText
            ? `${prevSeg.translatedText} ${seg.translatedText}`.trim()
            : seg.translatedText;
        }
      } else {
        if (prevSeg && (!maxWordsPerLine || maxWordsPerLine <= 0)) {
          onSegment?.(prevSeg);
        }
        segments.push(seg);
        if (maxWordsPerLine && maxWordsPerLine > 0) {
          onSegment?.(seg);
        }
      }
    }
  }

  if (segments.length > 0 && (!maxWordsPerLine || maxWordsPerLine <= 0)) {
    onSegment?.(segments[segments.length - 1]);
  }

  const finalModelUsed =
    geminiBatchModel && usedWhisperCount === 0
      ? geminiBatchModel
      : geminiBatchModel
      ? `${geminiBatchModel}+whisper (${effectiveModelId})`
      : effectiveModelId;

  return {
    segments,
    speakers,
    durationSec,
    modelUsed: finalModelUsed,
    languageUsed: effectiveLang,
    waveformPeaks,
    peaksPerSec,
  };
}
