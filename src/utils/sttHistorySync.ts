import type { CharacterProfile, DramaCue } from "../types/drama";

export const STT_HISTORY_STORAGE_KEY = "apsaradub_kiri_stt_history_v1";
export const STT_HISTORY_UPDATED_EVENT = "apsaradub:stt-history-updated";

export type SttLangOption = "auto" | "km" | "zh" | "en" | "th" | "vi" | "ja" | "ko";
export type SttModelOption = "accurate" | "balanced" | "fast" | "khmer";
export type SttTranslateOption = "none" | "km" | "en" | "zh";

export const STT_SPEAKER_PALETTE = [
  "#f59e0b",
  "#38bdf8",
  "#10b981",
  "#a78bfa",
  "#fb7185",
  "#2dd4bf",
];

export interface SttSpeaker {
  id: string;
  name: string;
  color: string;
  gender: "female" | "male";
  ageGroup: "child" | "teen" | "adult" | "senior";
}

export interface SttLine {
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
}

export interface SttSavedProjectItem {
  id: string;
  title: string;
  projectName: string;
  createdAt: string;
  durationSec: number;
  language: SttLangOption;
  modelUsed: string;
  speakers: SttSpeaker[];
  lines: SttLine[];
}

export function readSttHistory(): SttSavedProjectItem[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STT_HISTORY_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function writeSttHistory(items: SttSavedProjectItem[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      STT_HISTORY_STORAGE_KEY,
      JSON.stringify(items.slice(0, 40))
    );
    window.dispatchEvent(new CustomEvent(STT_HISTORY_UPDATED_EVENT));
  } catch {
    // ignore storage quota errors
  }
}

export function syncStudioCuesToSttHistory(params: {
  title: string;
  cues: DramaCue[];
  characters: CharacterProfile[];
  durationSec: number;
  language?: SttLangOption;
  modelUsed?: string;
  projectName?: string;
}): SttSavedProjectItem | null {
  if (typeof window === "undefined" || params.cues.length === 0) return null;

  const speakerMap = new Map<string, SttSpeaker>();
  const charById = new Map(params.characters.map((c) => [c.id, c]));

  params.cues.forEach((cue) => {
    if (!speakerMap.has(cue.speakerId)) {
      const idx = speakerMap.size;
      const ch = charById.get(cue.speakerId);
      speakerMap.set(cue.speakerId, {
        id: cue.speakerId,
        name: cue.speakerName || ch?.name || `តួអង្គ ${idx + 1}`,
        color: STT_SPEAKER_PALETTE[idx % STT_SPEAKER_PALETTE.length],
        gender: cue.speakerGender === "male" ? "male" : "female",
        ageGroup: cue.speakerAgeGroup || ch?.ageGroup || "adult",
      });
    }
  });

  const speakers = Array.from(speakerMap.values());
  const lines: SttLine[] = params.cues.map((cue, idx) => {
    const spk = speakerMap.get(cue.speakerId) || speakers[0];
    return {
      id: cue.id || `studio_stt_${Date.now()}_${idx}`,
      startSec: cue.startSec,
      endSec: cue.endSec,
      speakerId: spk.id,
      speakerName: spk.name,
      speakerColor: spk.color,
      speakerGender: spk.gender,
      speakerAgeGroup: spk.ageGroup,
      text: cue.chineseText || cue.khmerText,
      ...(cue.khmerText && cue.khmerText !== cue.chineseText
        ? { translatedText: cue.khmerText }
        : {}),
    };
  });

  const cleanTitle = (params.title || "Studio វីដេអូ")
    .replace(/\.[^.]+$/, "")
    .trim();

  const existing = readSttHistory();
  const matchExisting = existing.find(
    (item) =>
      item.title === cleanTitle &&
      Math.abs(item.durationSec - params.durationSec) < 1.0 &&
      item.projectName === (params.projectName || "រឿងភាគ")
  );
  const recordId = matchExisting?.id || `stt_studio_${Date.now()}`;

  const record: SttSavedProjectItem = {
    id: recordId,
    title: cleanTitle,
    projectName: params.projectName || "រឿងភាគ",
    createdAt: new Date().toISOString(),
    durationSec: params.durationSec,
    language: params.language || "auto",
    modelUsed: params.modelUsed || "kiri-whisper-keyless",
    speakers,
    lines,
  };

  writeSttHistory([record, ...existing.filter((item) => item.id !== recordId)]);
  return record;
}
