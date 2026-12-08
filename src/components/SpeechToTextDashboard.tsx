import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Clapperboard,
  Copy,
  Download,
  FileAudio,
  FileText,
  FolderPlus,
  History,
  Languages,
  Loader2,
  Mic,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Scissors,
  Search,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Users,
  X,
} from "lucide-react";
import { APSARA_VOICES, type ApsaraVoice } from "../data/apsaraCatalog";
import type { CharacterProfile, DramaCue } from "../types/drama";
import { formatSrtTimestamp, formatTimecode } from "../utils/audioMedia";
import { fetchJsonSafe, postSseStream } from "../utils/safeFetchJson";
import {
  readSttHistory,
  STT_HISTORY_STORAGE_KEY,
  STT_HISTORY_UPDATED_EVENT,
  STT_SPEAKER_PALETTE,
  type SttLangOption,
  type SttLine,
  type SttModelOption,
  type SttSavedProjectItem,
  type SttSpeaker,
  type SttTranslateOption,
} from "../utils/sttHistorySync";

export type {
  SttLangOption,
  SttLine,
  SttModelOption,
  SttSavedProjectItem,
  SttSpeaker,
  SttTranslateOption,
};

interface SpeechToTextDashboardProps {
  voices?: ApsaraVoice[];
  onSendToStudio: (payload: {
    cues: DramaCue[];
    characters: CharacterProfile[];
    file: File | null;
    durationSec: number;
  }) => void;
}

const HISTORY_STORAGE_KEY = STT_HISTORY_STORAGE_KEY;
const SPEAKER_PALETTE = STT_SPEAKER_PALETTE;

const LANG_OPTIONS: Array<{ value: SttLangOption; label: string }> = [
  { value: "auto", label: "ស្វ័យប្រវត្តិ (Auto)" },
  { value: "km", label: "ភាសាខ្មែរ (Khmer AI)" },
  { value: "zh", label: "ភាសាចិន (中文)" },
  { value: "en", label: "អង់គ្លេស (English)" },
  { value: "th", label: "ថៃ (ไทย)" },
  { value: "vi", label: "វៀតណាម (Tiếng Việt)" },
  { value: "ja", label: "ជប៉ុន (日本語)" },
  { value: "ko", label: "កូរ៉េ (한국어)" },
];

const DEFAULT_PROJECTS = ["ទូទៅ", "រឿងភាគ", "សម្ភាសន៍ & Podcast"];

function formatVttTimestamp(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = Math.floor(safe % 60);
  const ms = Math.round((safe - Math.floor(safe)) * 1000);
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(
    secs
  ).padStart(2, "0")}.${String(Math.min(999, ms)).padStart(3, "0")}`;
}

export const SpeechToTextDashboard: React.FC<SpeechToTextDashboardProps> = ({
  voices = APSARA_VOICES,
  onSendToStudio,
}) => {
  const [history, setHistory] = useState<SttSavedProjectItem[]>(() => readSttHistory());
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);
  const [projectFilter, setProjectFilter] = useState<string>("ទាំងអស់");
  const [customProjects, setCustomProjects] = useState<string[]>(DEFAULT_PROJECTS);
  const [selectedProject, setSelectedProject] = useState<string>("ទូទៅ");
  const [newProjectDraft, setNewProjectDraft] = useState<string>("");
  const [showNewProjectInput, setShowNewProjectInput] = useState<boolean>(false);

  // Audio / Media state
  const [mediaFile, setMediaFile] = useState<File | null>(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null);
  const [audioDurationSec, setAudioDurationSec] = useState<number>(0);
  const [waveformPeaks, setWaveformPeaks] = useState<number[]>([]);
  const [trimStartSec, setTrimStartSec] = useState<number>(0);
  const [trimEndSec, setTrimEndSec] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);

  // Mic Recorder state
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [recordingSec, setRecordingSec] = useState<number>(0);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recTimerRef = useRef<number | null>(null);

  // Transcription Engine Options (Zero API Key)
  const [language, setLanguage] = useState<SttLangOption>("auto");
  const [modelMode, setModelMode] = useState<SttModelOption>("balanced");
  const [translateTo, setTranslateTo] = useState<SttTranslateOption>("km");
  const [diarize, setDiarize] = useState<boolean>(true);
  const [maxWordsPerLine, setMaxWordsPerLine] = useState<number>(0);
  const [autoTranscribeOnInput, setAutoTranscribeOnInput] = useState<boolean>(true);

  // Transcript Results
  const [title, setTitle] = useState<string>("ការបំប្លែងសំឡេងថ្មី");
  const [lines, setLines] = useState<SttLine[]>([]);
  const [speakers, setSpeakers] = useState<SttSpeaker[]>([]);
  const [modelUsed, setModelUsed] = useState<string>("");
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isTranscribing, setIsTranscribing] = useState<boolean>(false);
  const [isTranslating, setIsTranslating] = useState<boolean>(false);
  const [notice, setNotice] = useState<{
    type: "info" | "success" | "error";
    message: string;
  } | null>(null);

  // Filters & UI state
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [speakerFilterId, setSpeakerFilterId] = useState<string>("all");
  const [copiedFlag, setCopiedFlag] = useState<boolean>(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const transcribeAbortRef = useRef<AbortController | null>(null);

  // Persist history to localStorage & sync updates from Studio Listen & Split
  useEffect(() => {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history.slice(0, 40)));
    } catch {
      // ignore storage quota errors
    }
  }, [history]);

  useEffect(() => {
    const onHistorySync = () => {
      setHistory(readSttHistory());
    };
    window.addEventListener(STT_HISTORY_UPDATED_EVENT, onHistorySync);
    return () => {
      window.removeEventListener(STT_HISTORY_UPDATED_EVENT, onHistorySync);
    };
  }, []);

  // Clean up object URLs on unmount
  useEffect(() => {
    return () => {
      if (audioPreviewUrl?.startsWith("blob:")) {
        URL.revokeObjectURL(audioPreviewUrl);
      }
      if (recTimerRef.current !== null) {
        window.clearInterval(recTimerRef.current);
      }
    };
  }, [audioPreviewUrl]);

  // Sync audio playback time
  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    el.playbackRate = playbackSpeed;
  }, [playbackSpeed]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    const onTime = () => setCurrentTime(el.currentTime);
    const onEnd = () => setIsPlaying(false);
    el.addEventListener("timeupdate", onTime);
    el.addEventListener("ended", onEnd);
    return () => {
      el.removeEventListener("timeupdate", onTime);
      el.removeEventListener("ended", onEnd);
    };
  }, [audioPreviewUrl]);

  const saveCurrentToHistory = useCallback(
    (
      nextTitle: string,
      nextLines: SttLine[],
      nextSpeakers: SttSpeaker[],
      nextDur: number,
      usedModel: string
    ) => {
      if (nextLines.length === 0) return;
      const itemId = activeHistoryId || `stt_proj_${Date.now()}`;
      const record: SttSavedProjectItem = {
        id: itemId,
        title: nextTitle || "ការបំប្លែងសំឡេង",
        projectName: selectedProject,
        createdAt: new Date().toISOString(),
        durationSec: nextDur,
        language,
        modelUsed: usedModel || "whisper-keyless",
        speakers: nextSpeakers,
        lines: nextLines,
      };
      setActiveHistoryId(itemId);
      setHistory((prev) => [record, ...prev.filter((h) => h.id !== itemId)].slice(0, 40));
    },
    [activeHistoryId, language, selectedProject]
  );

  const runTranscribe = useCallback(
    async (
      targetFile: File,
      overrideTrimStart?: number,
      overrideTrimEnd?: number,
      overrideDuration?: number
    ) => {
      transcribeAbortRef.current?.abort();
      const ctrl = new AbortController();
      transcribeAbortRef.current = ctrl;

      const tStart =
        typeof overrideTrimStart === "number" ? overrideTrimStart : trimStartSec;
      const tEnd =
        typeof overrideTrimEnd === "number" ? overrideTrimEnd : trimEndSec;
      const durForSave =
        typeof overrideDuration === "number" ? overrideDuration : audioDurationSec;

      setIsTranscribing(true);
      setLines([]);
      setSpeakers([]);
      setNotice({
        type: "info",
        message: "កំពុងដំណើរការបំប្លែងសំឡេងទៅជាអត្ថបទដោយស្វ័យប្រវត្តិ (គ្មាន API Key)...",
      });

      const dotIdx = targetFile.name.lastIndexOf(".");
      const ext = dotIdx >= 0 ? targetFile.name.slice(dotIdx) : ".wav";
      const qs = new URLSearchParams({
        ext,
        language,
        modelMode,
        diarize: String(diarize),
        translateTo,
        maxWordsPerLine: String(maxWordsPerLine),
      });
      if (tStart > 0.05) qs.set("trimStartSec", String(tStart));
      if (tEnd > tStart + 0.3 && (durForSave <= 0 || tEnd < durForSave - 0.1)) {
        qs.set("trimEndSec", String(tEnd));
      }

      const collectedLines: SttLine[] = [];
      let finalSpeakers: SttSpeaker[] = [];
      let finalDur = durForSave;
      let finalModel = "";

      try {
        await postSseStream<Record<string, unknown>>(
          `/api/stt/transcribe-stream?${qs.toString()}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: targetFile,
            signal: ctrl.signal,
          },
          (eventName, payload) => {
            if (ctrl.signal.aborted || !payload) return;
            if (eventName === "meta") {
              const peaks = Array.isArray(payload.waveformPeaks)
                ? (payload.waveformPeaks as number[])
                : [];
              if (peaks.length > 0) setWaveformPeaks(peaks);
              if (typeof payload.durationSec === "number" && durForSave <= 0) {
                finalDur = payload.durationSec;
                setAudioDurationSec(payload.durationSec);
                setTrimEndSec(payload.durationSec);
              }
            } else if (eventName === "segment") {
              const seg = payload as unknown as SttLine;
              collectedLines.push(seg);
              setLines([...collectedLines]);
              setSpeakers((prev) => {
                if (prev.some((s) => s.id === seg.speakerId)) return prev;
                const nextSpk: SttSpeaker = {
                  id: seg.speakerId,
                  name: seg.speakerName,
                  color: seg.speakerColor,
                  gender: seg.speakerGender,
                  ageGroup: seg.speakerAgeGroup,
                };
                finalSpeakers = [...prev, nextSpk];
                return finalSpeakers;
              });
            } else if (eventName === "done") {
              if (Array.isArray(payload.segments) && payload.segments.length > 0) {
                collectedLines.splice(
                  0,
                  collectedLines.length,
                  ...(payload.segments as SttLine[])
                );
                setLines([...collectedLines]);
              }
              if (Array.isArray(payload.speakers)) {
                finalSpeakers = payload.speakers as SttSpeaker[];
                setSpeakers(finalSpeakers);
              }
              if (typeof payload.modelUsed === "string") {
                finalModel = payload.modelUsed;
                setModelUsed(finalModel);
              }
            }
          },
          { fallbackError: "មិនអាចបំប្លែងសំឡេងទៅជាអត្ថបទបានទេ" }
        );

        if (ctrl.signal.aborted) return;

        if (collectedLines.length === 0) {
          setNotice({
            type: "info",
            message: "មិនបានរកឃើញសំឡេងនិយាយច្បាស់ក្នុងចន្លោះពេលនេះទេ។",
          });
        } else {
          const cleanTitle = targetFile.name.replace(/\.[^.]+$/, "") || title;
          setTitle(cleanTitle);
          saveCurrentToHistory(
            cleanTitle,
            collectedLines,
            finalSpeakers,
            finalDur,
            finalModel
          );
          setNotice({
            type: "success",
            message: `បានបំប្លែង ${collectedLines.length} ឃ្លា (${finalSpeakers.length} តួអង្គ) រួចរាល់ដោយមិនប្រើ API Key!`,
          });
        }
      } catch (err) {
        if (ctrl.signal.aborted) return;
        setNotice({
          type: "error",
          message:
            err instanceof Error
              ? err.message
              : "មានបញ្ហាក្នុងការបំប្លែងសំឡេងទៅជាអត្ថបទ",
        });
      } finally {
        if (transcribeAbortRef.current === ctrl) {
          transcribeAbortRef.current = null;
        }
        setIsTranscribing(false);
      }
    },
    [
      audioDurationSec,
      diarize,
      language,
      maxWordsPerLine,
      modelMode,
      saveCurrentToHistory,
      title,
      translateTo,
      trimEndSec,
      trimStartSec,
    ]
  );

  const loadAudioFile = useCallback(
    async (file: File) => {
      transcribeAbortRef.current?.abort();
      setActiveHistoryId(null);
      setMediaFile(file);
      const cleanName = file.name.replace(/\.[^.]+$/, "") || "សំឡេងថ្មី";
      setTitle(cleanName);
      setLines([]);
      setSpeakers([]);
      setCurrentTime(0);
      setIsPlaying(false);
      setIsAnalyzing(true);
      setNotice({
        type: "info",
        message: `កំពុងវិភាគរលកសំឡេងពី «${file.name}»...`,
      });

      const dotIdx = file.name.lastIndexOf(".");
      const ext = dotIdx >= 0 ? file.name.slice(dotIdx) : ".wav";

      try {
        const res = await fetchJsonSafe<{
          durationSec: number;
          waveformPeaks: number[];
          wavBase64: string;
        }>(
          `/api/stt/analyze?ext=${encodeURIComponent(ext)}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: file,
          },
          { fallbackError: "មិនអាចបើកឯកសារសំឡេងនេះបានទេ" }
        );

        const wavBytes = Uint8Array.from(atob(res.wavBase64), (c) => c.charCodeAt(0));
        const previewBlob = new Blob([wavBytes], { type: "audio/wav" });
        const nextUrl = URL.createObjectURL(previewBlob);
        if (audioPreviewUrl?.startsWith("blob:")) {
          URL.revokeObjectURL(audioPreviewUrl);
        }
        setAudioPreviewUrl(nextUrl);
        setAudioDurationSec(res.durationSec);
        setWaveformPeaks(res.waveformPeaks || []);
        setTrimStartSec(0);
        setTrimEndSec(res.durationSec);
        setIsAnalyzing(false);

        if (autoTranscribeOnInput) {
          await runTranscribe(file, 0, res.durationSec, res.durationSec);
        } else {
          setNotice({
            type: "success",
            message: `បានផ្ទុក «${file.name}» (${res.durationSec.toFixed(1)}s)។ អាចកាត់តម្រឹម ឬចុចបំប្លែងឥឡូវ។`,
          });
        }
      } catch (err) {
        setIsAnalyzing(false);
        const fallbackUrl = URL.createObjectURL(file);
        if (audioPreviewUrl?.startsWith("blob:")) {
          URL.revokeObjectURL(audioPreviewUrl);
        }
        setAudioPreviewUrl(fallbackUrl);
        setNotice({
          type: "error",
          message:
            err instanceof Error ? err.message : "មិនអាចវិភាគរលកសំឡេងបានទេ",
        });
      }
    },
    [audioPreviewUrl, autoTranscribeOnInput, runTranscribe]
  );

  // Browser Microphone Recording
  const handleToggleRecording = async () => {
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      if (recTimerRef.current !== null) {
        window.clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "audio/webm";
      const recorder = new MediaRecorder(stream, { mimeType });
      recordedChunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordedChunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(recordedChunksRef.current, { type: mimeType });
        const stamp = new Date().toLocaleTimeString("en-GB", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }).replace(/:/g, "-");
        const recFile = new File([blob], `mic-recording-${stamp}.webm`, {
          type: mimeType,
        });
        void loadAudioFile(recFile);
      };
      mediaRecorderRef.current = recorder;
      recorder.start(250);
      setIsRecording(true);
      setRecordingSec(0);
      recTimerRef.current = window.setInterval(() => {
        setRecordingSec((s) => s + 0.1);
      }, 100);
    } catch {
      setNotice({
        type: "error",
        message: "មិនអាចបើកមីក្រូហ្វូនបានទេ — សូមអនុញ្ញាត Microphone ក្នុង Browser ជាមុនសិន។",
      });
    }
  };

  const handleTogglePlay = () => {
    const el = audioRef.current;
    if (!el || !audioPreviewUrl) return;
    if (isPlaying) {
      el.pause();
      setIsPlaying(false);
    } else {
      if (el.currentTime < trimStartSec || el.currentTime >= trimEndSec) {
        el.currentTime = trimStartSec;
      }
      void el.play().catch(() => {});
      setIsPlaying(true);
    }
  };

  const handleSeekAndPlay = (timeSec: number) => {
    const el = audioRef.current;
    if (!el || !audioPreviewUrl) return;
    const clamped = Math.max(0, Math.min(audioDurationSec || 9999, timeSec));
    el.currentTime = clamped;
    setCurrentTime(clamped);
    if (!isPlaying) {
      void el.play().catch(() => {});
      setIsPlaying(true);
    }
  };

  const handleRenameSpeaker = (speakerId: string, newName: string) => {
    setSpeakers((prev) =>
      prev.map((s) => (s.id === speakerId ? { ...s, name: newName } : s))
    );
    setLines((prev) =>
      prev.map((l) => (l.speakerId === speakerId ? { ...l, speakerName: newName } : l))
    );
  };

  const handleRecolorSpeaker = (speakerId: string, newColor: string) => {
    setSpeakers((prev) =>
      prev.map((s) => (s.id === speakerId ? { ...s, color: newColor } : s))
    );
    setLines((prev) =>
      prev.map((l) =>
        l.speakerId === speakerId ? { ...l, speakerColor: newColor } : l
      )
    );
  };

  const handleTranslateCurrentLines = async (target: SttTranslateOption) => {
    if (lines.length === 0 || target === "none") return;
    setIsTranslating(true);
    try {
      const data = await fetchJsonSafe<{
        engineUsed?: string;
        translations: Array<{
          id: string;
          translatedText: string;
          correctedSourceText?: string;
        }>;
      }>(
        "/api/stt/translate",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            lines: lines.map((l) => ({
              id: l.id,
              text: l.text,
              speakerName: l.speakerName,
              speakerGender: l.speakerGender,
            })),
            sourceLang: language,
            targetLang: target,
          }),
        },
        { fallbackError: "បកប្រែមិនបានជោគជ័យ" }
      );
      const map = new Map(
        (data.translations || []).map((t) => [t.id, t])
      );
      const nextLines = lines.map((l) => {
        const item = map.get(l.id);
        if (!item) return l;
        return {
          ...l,
          text: item.correctedSourceText || l.text,
          translatedText: item.translatedText ?? l.translatedText,
        };
      });
      setLines(nextLines);
      if (activeHistoryId) {
        setHistory((prev) =>
          prev.map((h) =>
            h.id === activeHistoryId ? { ...h, lines: nextLines } : h
          )
        );
      }
      setNotice({
        type: "success",
        message: "បានស្តាប់ផ្ទៀងផ្ទាត់ និងបកប្រែគ្រប់ឃ្លាបានត្រឹមត្រូវរួចរាល់!",
      });
    } catch (err) {
      setNotice({
        type: "error",
        message: err instanceof Error ? err.message : "បកប្រែបរាជ័យ",
      });
    } finally {
      setIsTranslating(false);
    }
  };

  // Multi-Format Export (SRT, VTT, JSON, TXT, CSV) matching Kiri TTS
  const handleExport = (fmt: "srt" | "vtt" | "json" | "txt" | "csv") => {
    if (lines.length === 0) return;
    const baseName = (title || "kiri-transcript").replace(/[^\w\u1780-\u17FF-]+/g, "_");
    let content = "";
    let mime = "text/plain;charset=utf-8";

    if (fmt === "srt") {
      content = lines
        .map((l, idx) => {
          const body = l.translatedText ? `${l.translatedText}\n${l.text}` : l.text;
          return `${idx + 1}\n${formatSrtTimestamp(l.startSec)} --> ${formatSrtTimestamp(
            l.endSec
          )}\n[${l.speakerName}] ${body}\n`;
        })
        .join("\n");
    } else if (fmt === "vtt") {
      content =
        "WEBVTT\n\n" +
        lines
          .map((l) => {
            const body = l.translatedText ? `${l.translatedText}\n${l.text}` : l.text;
            return `${formatVttTimestamp(l.startSec)} --> ${formatVttTimestamp(
              l.endSec
            )}\n<v ${l.speakerName}>${body}\n`;
          })
          .join("\n");
      mime = "text/vtt;charset=utf-8";
    } else if (fmt === "json") {
      content = JSON.stringify(
        {
          title,
          project: selectedProject,
          durationSec: audioDurationSec,
          language,
          modelUsed,
          speakers,
          segments: lines,
        },
        null,
        2
      );
      mime = "application/json;charset=utf-8";
    } else if (fmt === "csv") {
      const esc = (v: string) => `"${String(v || "").replace(/"/g, '""')}"`;
      const header = "index,start_sec,end_sec,speaker,speaker_color,text,translation";
      const rows = lines.map((l, i) =>
        [
          i + 1,
          l.startSec.toFixed(2),
          l.endSec.toFixed(2),
          esc(l.speakerName),
          esc(l.speakerColor),
          esc(l.text),
          esc(l.translatedText || ""),
        ].join(",")
      );
      content = [header, ...rows].join("\n");
      mime = "text/csv;charset=utf-8";
    } else {
      content = lines
        .map(
          (l) =>
            `[${formatTimecode(l.startSec)} - ${formatTimecode(l.endSec)}] ${
              l.speakerName
            }: ${l.text}${l.translatedText ? `\n  -> ${l.translatedText}` : ""}`
        )
        .join("\n");
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${baseName}.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyAll = async () => {
    if (lines.length === 0) return;
    const text = lines
      .map(
        (l) =>
          `[${formatTimecode(l.startSec)}] ${l.speakerName}: ${l.text}${
            l.translatedText ? ` (${l.translatedText})` : ""
          }`
      )
      .join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopiedFlag(true);
      window.setTimeout(() => setCopiedFlag(false), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const handleSendTranscriptToStudio = () => {
    if (lines.length === 0) return;
    const voicePool = voices.length > 0 ? voices : APSARA_VOICES;
    const femaleVoices = voicePool.filter((v) => v.gender === "female");
    const maleVoices = voicePool.filter((v) => v.gender === "male");
    let fIdx = 0;
    let mIdx = 0;

    const charList: CharacterProfile[] = speakers.map((spk, idx) => {
      const pool = spk.gender === "male" ? maleVoices : femaleVoices;
      const v =
        pool.length > 0
          ? spk.gender === "male"
            ? pool[mIdx++ % pool.length]
            : pool[fIdx++ % pool.length]
          : voicePool[0];
      return {
        id: `stt_char_${idx}_${spk.id}`,
        name: spk.name,
        gender: spk.gender,
        ageGroup: spk.ageGroup,
        roleLabel: spk.gender === "male" ? "តួអង្គប្រុស" : "តួអង្គស្រី",
        defaultVoiceId: (v || APSARA_VOICES[0]).id,
        defaultEmotion: "natural",
      };
    });

    const charBySpkId = new Map(
      speakers.map((s, idx) => [s.id, charList[idx]])
    );

    const cues: DramaCue[] = lines.map((l, idx) => {
      const char = charBySpkId.get(l.speakerId) || charList[0];
      return {
        id: `stt_cue_${Date.now()}_${idx}`,
        startSec: l.startSec,
        endSec: Math.max(l.startSec + 0.4, l.endSec),
        speakerId: char?.id || "char_1",
        speakerName: l.speakerName,
        speakerGender: l.speakerGender,
        speakerAgeGroup: l.speakerAgeGroup,
        chineseText: l.text,
        khmerText: l.translatedText || l.text,
        voiceId: char?.defaultVoiceId || APSARA_VOICES[0].id,
        emotion: "natural",
        breathLevel: "natural",
        preset: "storyteller",
        fitToCue: true,
      };
    });

    const maxEnd = Math.max(
      audioDurationSec,
      ...cues.map((c) => c.endSec)
    );
    onSendToStudio({
      cues,
      characters: charList,
      file: mediaFile,
      durationSec: Math.max(5, maxEnd),
    });
  };

  const filteredLines = useMemo(() => {
    return lines.filter((l) => {
      if (speakerFilterId !== "all" && l.speakerId !== speakerFilterId) {
        return false;
      }
      if (!searchQuery.trim()) return true;
      const q = searchQuery.trim().toLowerCase();
      return (
        l.text.toLowerCase().includes(q) ||
        (l.translatedText || "").toLowerCase().includes(q) ||
        l.speakerName.toLowerCase().includes(q)
      );
    });
  }, [lines, searchQuery, speakerFilterId]);

  const filteredHistory = useMemo(() => {
    if (projectFilter === "ទាំងអស់") return history;
    return history.filter((h) => h.projectName === projectFilter);
  }, [history, projectFilter]);

  const loadHistoryItem = (item: SttSavedProjectItem) => {
    setActiveHistoryId(item.id);
    setTitle(item.title);
    setSelectedProject(item.projectName);
    setLanguage(item.language);
    setModelUsed(item.modelUsed);
    setSpeakers(item.speakers);
    setLines(item.lines);
    setAudioDurationSec(item.durationSec);
    setNotice({
      type: "info",
      message: `បានបើកឯកសារ «${item.title}» (${item.lines.length} ឃ្លា) ពីប្រវត្តិ។`,
    });
  };

  return (
    <div className="max-w-[1680px] w-full mx-auto px-4 md:px-6 py-5 flex flex-col lg:flex-row gap-5">
      <audio ref={audioRef} src={audioPreviewUrl ?? undefined} className="hidden" />
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,video/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void loadAudioFile(f);
          e.target.value = "";
        }}
      />

      {/* Left Sidebar: Projects & History (Kiri TTS Dashboard Clone) */}
      <aside className="w-full lg:w-[270px] shrink-0 bg-[#121722] border border-white/10 rounded-xl p-4 flex flex-col gap-4 self-start lg:sticky lg:top-4">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-white">ប្រវត្តិ &amp; Projects</h2>
          </div>
          <button
            type="button"
            onClick={() => setShowNewProjectInput((v) => !v)}
            className="p-1.5 rounded-md border border-white/10 hover:bg-white/10 text-slate-300 hover:text-white"
            title="បង្កើត Project ថ្មី"
          >
            <FolderPlus className="w-3.5 h-3.5" />
          </button>
        </div>

        {showNewProjectInput && (
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={newProjectDraft}
              onChange={(e) => setNewProjectDraft(e.target.value)}
              placeholder="ឈ្មោះ Project..."
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-md bg-[#0B0E14] border border-white/10 text-xs text-white focus:outline-none focus:border-amber-500/60"
            />
            <button
              type="button"
              onClick={() => {
                const name = newProjectDraft.trim();
                if (name && !customProjects.includes(name)) {
                  setCustomProjects((p) => [...p, name]);
                  setSelectedProject(name);
                }
                setNewProjectDraft("");
                setShowNewProjectInput(false);
              }}
              className="px-2.5 py-1.5 rounded-md bg-amber-500 text-slate-950 text-xs font-semibold shrink-0"
            >
              បន្ថែម
            </button>
          </div>
        )}

        {/* Project Filter Tabs */}
        <div className="flex flex-wrap gap-1">
          {["ទាំងអស់", ...customProjects].map((proj) => (
            <button
              key={proj}
              type="button"
              onClick={() => setProjectFilter(proj)}
              className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors whitespace-nowrap ${
                projectFilter === proj
                  ? "bg-amber-500/20 text-amber-200 border border-amber-500/40"
                  : "bg-[#0B0E14] text-slate-400 border border-white/10 hover:text-white"
              }`}
            >
              {proj}
            </button>
          ))}
        </div>

        {/* History Items */}
        <div className="space-y-1.5 max-h-[420px] overflow-y-auto pr-0.5">
          {filteredHistory.length === 0 ? (
            <p className="text-xs text-slate-500 py-6 text-center">
              មិនទាន់មានប្រវត្តិបំប្លែងសំឡេងនៅឡើយទេ
            </p>
          ) : (
            filteredHistory.map((item) => {
              const isSelected = item.id === activeHistoryId;
              return (
                <div
                  key={item.id}
                  className={`group rounded-lg border p-2.5 transition-colors ${
                    isSelected
                      ? "bg-amber-500/10 border-amber-500/40"
                      : "bg-[#0B0E14] border-white/10 hover:border-white/25"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => loadHistoryItem(item)}
                      className="text-left min-w-0 flex-1"
                    >
                      <div className="text-xs font-medium text-white truncate">
                        {item.title}
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5 font-mono-tabular">
                        {item.projectName} · {item.lines.length} ឃ្លា ·{" "}
                        {item.durationSec.toFixed(1)}s
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setHistory((prev) => prev.filter((h) => h.id !== item.id));
                        if (activeHistoryId === item.id) setActiveHistoryId(null);
                      }}
                      className="p-1 text-slate-500 hover:text-rose-400 opacity-70 group-hover:opacity-100 shrink-0"
                      title="លុបចេញពីប្រវត្តិ"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Speech-to-Text Workspace */}
      <div className="flex-1 min-w-0 space-y-4">
        {/* Top Action & Input Header */}
        <div className="bg-[#121722] border border-white/10 rounded-xl p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5 min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold text-white">
                  Speech-to-Text Studio
                </h1>
                <span className="text-xs text-emerald-400">
                  · ដំណើរការស្វ័យប្រវត្តិ (Kiri AI Speech-to-Text &amp; Smart Translate)
                </span>
              </div>
              <p className="text-xs text-slate-400">
                បញ្ចូលឯកសារសំឡេង/វីដេអូ ឬថតសំឡេងផ្ទាល់ · កាត់តម្រឹម · ចាប់តួអង្គស្វ័យប្រវត្តិ · នាំចេញ SRT, VTT, JSON, TXT, CSV
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-3.5 py-2 rounded-lg border border-white/15 bg-white/5 hover:bg-white/10 text-xs font-medium text-white flex items-center gap-2 whitespace-nowrap shrink-0"
              >
                <Upload className="w-4 h-4 text-amber-400" />
                <span>ផ្ទុកឯកសារ (MP3/WAV/MP4)</span>
              </button>

              <button
                type="button"
                onClick={() => void handleToggleRecording()}
                className={`px-3.5 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 whitespace-nowrap shrink-0 transition-colors ${
                  isRecording
                    ? "bg-rose-500 hover:bg-rose-400 text-white"
                    : "bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-emerald-200"
                }`}
              >
                {isRecording ? (
                  <>
                    <Square className="w-3.5 h-3.5 fill-current" />
                    <span className="font-mono-tabular">
                      ឈប់ថត ({recordingSec.toFixed(1)}s)
                    </span>
                  </>
                ) : (
                  <>
                    <Mic className="w-4 h-4" />
                    <span>ថតសំឡេងផ្ទាល់</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {notice && (
            <div
              className={`px-3.5 py-2 rounded-lg border text-xs flex items-center justify-between gap-3 ${
                notice.type === "error"
                  ? "bg-rose-500/10 border-rose-500/40 text-rose-300"
                  : notice.type === "success"
                  ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-300"
                  : "bg-amber-500/10 border-amber-500/40 text-amber-200"
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                {isTranscribing || isAnalyzing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5 shrink-0" />
                )}
                <span className="truncate">{notice.message}</span>
              </div>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="text-slate-400 hover:text-white shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Drag & Drop Zone + Interactive Waveform & Audio Trimmer */}
          {!mediaFile && !audioPreviewUrl ? (
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const f = e.dataTransfer.files?.[0];
                if (f) void loadAudioFile(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className="border border-dashed border-white/20 hover:border-amber-400/60 bg-[#0B0E14] rounded-xl py-8 px-4 text-center cursor-pointer transition-colors space-y-2"
            >
              <FileAudio className="w-8 h-8 text-amber-400 mx-auto" />
              <div className="text-sm font-medium text-white">
                ទម្លាក់ឯកសារសំឡេង ឬវីដេអូនៅទីនេះ ឬចុចដើម្បីជ្រើសរើស
              </div>
              <div className="text-xs text-slate-400">
                គាំទ្រ MP3, WAV, M4A, MP4, WebM, MKV · បំប្លែងស្វ័យប្រវត្តិដោយគ្មាន API Key
              </div>
            </div>
          ) : (
            <div className="bg-[#0B0E14] border border-white/10 rounded-xl p-3.5 space-y-3">
              {/* Player & Trim Summary Row */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <button
                    type="button"
                    disabled={!audioPreviewUrl}
                    onClick={handleTogglePlay}
                    className="w-9 h-9 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 flex items-center justify-center shrink-0"
                    aria-label={isPlaying ? "Pause" : "Play"}
                  >
                    {isPlaying ? (
                      <Pause className="w-4 h-4 fill-current" />
                    ) : (
                      <Play className="w-4 h-4 fill-current ml-0.5" />
                    )}
                  </button>
                  <div className="min-w-0">
                    <input
                      type="text"
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      className="bg-transparent text-xs font-semibold text-white focus:outline-none border-b border-transparent focus:border-amber-500/60 w-56 max-w-full"
                    />
                    <div className="text-[11px] font-mono-tabular text-slate-400">
                      {formatTimecode(currentTime)} / {formatTimecode(audioDurationSec)}
                      {trimEndSec - trimStartSec < audioDurationSec - 0.2 && (
                        <span className="text-amber-300 ml-2">
                          · កាត់តម្រឹម៖ {formatTimecode(trimStartSec)}–
                          {formatTimecode(trimEndSec)}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  {([0.75, 1, 1.25, 1.5] as const).map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      onClick={() => setPlaybackSpeed(spd)}
                      className={`px-2 py-1 rounded text-[11px] font-mono-tabular border ${
                        playbackSpeed === spd
                          ? "bg-amber-500/20 border-amber-500/50 text-amber-200"
                          : "bg-white/5 border-white/10 text-slate-400 hover:text-white"
                      }`}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>
              </div>

              {/* Waveform Visual + Trim Selection Overlay */}
              {waveformPeaks.length > 0 && (
                <div
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const ratio = Math.max(
                      0,
                      Math.min(1, (e.clientX - rect.left) / rect.width)
                    );
                    handleSeekAndPlay(ratio * audioDurationSec);
                  }}
                  className="relative h-14 bg-[#121722] rounded-lg border border-white/10 overflow-hidden cursor-pointer flex items-center px-1 gap-[2px]"
                >
                  {audioDurationSec > 0 && (
                    <div
                      className="absolute top-0 bottom-0 bg-amber-500/12 border-x border-amber-400/70 pointer-events-none"
                      style={{
                        left: `${(trimStartSec / audioDurationSec) * 100}%`,
                        width: `${Math.max(
                          1,
                          ((trimEndSec - trimStartSec) / audioDurationSec) * 100
                        )}%`,
                      }}
                    />
                  )}
                  {waveformPeaks.slice(0, 140).map((pk, idx) => (
                    <div
                      key={idx}
                      className="flex-1 bg-sky-400/70 rounded-full min-w-[1px]"
                      style={{ height: `${Math.max(12, Math.round(pk * 100))}%` }}
                    />
                  ))}
                  {audioDurationSec > 0 && (
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-white shadow pointer-events-none"
                      style={{
                        left: `${(currentTime / audioDurationSec) * 100}%`,
                      }}
                    />
                  )}
                </div>
              )}

              {/* Audio Trimmer Controls */}
              {audioDurationSec > 1 && (
                <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="flex items-center gap-1.5 text-slate-300">
                      <Scissors className="w-3.5 h-3.5 text-amber-400" />
                      <span>កាត់តម្រឹមមុនបំប្លែង៖</span>
                    </span>
                    <label className="flex items-center gap-1.5 text-slate-400">
                      <span>ចាប់ផ្តើម</span>
                      <input
                        type="number"
                        min={0}
                        max={Math.max(0, trimEndSec - 0.5)}
                        step={0.5}
                        value={Number(trimStartSec.toFixed(1))}
                        onChange={(e) =>
                          setTrimStartSec(
                            Math.max(0, Math.min(trimEndSec - 0.5, Number(e.target.value) || 0))
                          )
                        }
                        className="w-16 px-2 py-1 rounded bg-[#121722] border border-white/10 font-mono-tabular text-white"
                      />
                    </label>
                    <label className="flex items-center gap-1.5 text-slate-400">
                      <span>ដល់</span>
                      <input
                        type="number"
                        min={trimStartSec + 0.5}
                        max={audioDurationSec}
                        step={0.5}
                        value={Number(trimEndSec.toFixed(1))}
                        onChange={(e) =>
                          setTrimEndSec(
                            Math.min(
                              audioDurationSec,
                              Math.max(trimStartSec + 0.5, Number(e.target.value) || audioDurationSec)
                            )
                          )
                        }
                        className="w-16 px-2 py-1 rounded bg-[#121722] border border-white/10 font-mono-tabular text-white"
                      />
                    </label>
                    <button
                      type="button"
                      onClick={() => {
                        setTrimStartSec(0);
                        setTrimEndSec(audioDurationSec);
                      }}
                      className="text-slate-400 hover:text-amber-300 flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>ពេញសំឡេង</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Engine Configuration & Action Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 pt-1">
            <label className="space-y-1">
              <span className="text-[11px] text-slate-400 block">ភាសាសំឡេង</span>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value as SttLangOption)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white"
              >
                {LANG_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[11px] text-slate-400 block">ម៉ូដែល Kiri STT</span>
              <select
                value={modelMode}
                onChange={(e) => setModelMode(e.target.value as SttModelOption)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white"
              >
                <option value="accurate">ច្បាស់បំផុត (Kiri HD AI)</option>
                <option value="balanced">ស្តង់ដា (Kiri AI + Whisper Base)</option>
                <option value="fast">លឿនបំផុត (Whisper Tiny)</option>
                <option value="khmer">ខ្មែរសុទ្ធ (Khmer Whisper)</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[11px] text-slate-400 block">បកប្រែស្វ័យប្រវត្តិ</span>
              <select
                value={translateTo}
                onChange={(e) => setTranslateTo(e.target.value as SttTranslateOption)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white"
              >
                <option value="none">មិនបកប្រែ</option>
                <option value="km">បកប្រែ → ភាសាខ្មែរ</option>
                <option value="en">បកប្រែ → English</option>
                <option value="zh">បកប្រែ → 中文</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[11px] text-slate-400 block">ពាក្យ/ជួរ (SRT)</span>
              <select
                value={maxWordsPerLine}
                onChange={(e) => setMaxWordsPerLine(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white"
              >
                <option value={0}>ស្វ័យប្រវត្តិ (Auto)</option>
                <option value={5}>5 ពាក្យ / ជួរ</option>
                <option value={8}>8 ពាក្យ / ជួរ</option>
                <option value={12}>12 ពាក្យ / ជួរ</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[11px] text-slate-400 block">រក្សាទុកក្នុង Project</span>
              <select
                value={selectedProject}
                onChange={(e) => setSelectedProject(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white"
              >
                {customProjects.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </label>

            <div className="flex flex-col justify-end">
              {isTranscribing ? (
                <button
                  type="button"
                  onClick={() => transcribeAbortRef.current?.abort()}
                  className="w-full py-2 px-3 rounded-lg bg-rose-500 hover:bg-rose-400 text-white text-xs font-semibold flex items-center justify-center gap-1.5 whitespace-nowrap"
                >
                  <X className="w-3.5 h-3.5" />
                  <span>បោះបង់</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!mediaFile}
                  onClick={() => mediaFile && void runTranscribe(mediaFile)}
                  className="w-full py-2 px-3 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 text-xs font-semibold flex items-center justify-center gap-1.5 whitespace-nowrap"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>បំប្លែងឥឡូវ</span>
                </button>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300 pt-1">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={diarize}
                onChange={(e) => setDiarize(e.target.checked)}
                className="accent-amber-500"
              />
              <span>បំបែកអ្នកនិយាយស្វ័យប្រវត្តិ (Speaker Diarization)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={autoTranscribeOnInput}
                onChange={(e) => setAutoTranscribeOnInput(e.target.checked)}
                className="accent-amber-500"
              />
              <span>បំប្លែងស្វ័យប្រវត្តិភ្លាមពេលផ្ទុក ឬថតចប់</span>
            </label>
          </div>
        </div>

        {/* Speakers Manager Bar (Rename & Color Code Speakers) */}
        {speakers.length > 0 && (
          <div className="bg-[#121722] border border-white/10 rounded-xl p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-white">
                <Users className="w-4 h-4 text-sky-400" />
                <span>អ្នកនិយាយដែលរកឃើញ ({speakers.length})</span>
              </div>
              {speakerFilterId !== "all" && (
                <button
                  type="button"
                  onClick={() => setSpeakerFilterId("all")}
                  className="text-[11px] text-amber-300 hover:underline"
                >
                  បង្ហាញអ្នកនិយាយទាំងអស់
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              {speakers.map((spk) => (
                <div
                  key={spk.id}
                  className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10"
                >
                  <div className="flex items-center gap-1">
                    {SPEAKER_PALETTE.map((col) => (
                      <button
                        key={col}
                        type="button"
                        onClick={() => handleRecolorSpeaker(spk.id, col)}
                        className={`w-3 h-3 rounded-full transition-transform ${
                          spk.color === col ? "scale-125 ring-2 ring-white" : "opacity-55 hover:opacity-100"
                        }`}
                        style={{ backgroundColor: col }}
                        aria-label={`Color ${col}`}
                      />
                    ))}
                  </div>
                  <input
                    type="text"
                    value={spk.name}
                    onChange={(e) => handleRenameSpeaker(spk.id, e.target.value)}
                    className="w-28 bg-transparent text-xs text-white font-medium focus:outline-none border-b border-white/10 focus:border-amber-400"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      setSpeakerFilterId((prev) => (prev === spk.id ? "all" : spk.id))
                    }
                    className={`text-[10px] px-1.5 py-0.5 rounded ${
                      speakerFilterId === spk.id
                        ? "bg-amber-500 text-slate-950 font-semibold"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Filter
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Transcript Editor & Export Toolbar */}
        <div className="bg-[#121722] border border-white/10 rounded-xl overflow-hidden">
          <div className="p-3.5 border-b border-white/10 flex flex-wrap items-center justify-between gap-3 bg-[#0F141E]">
            <div className="flex flex-wrap items-center gap-2.5">
              <div className="relative w-56">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="ស្វែងរកអត្ថបទ..."
                  className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white focus:outline-none focus:border-amber-500/60"
                />
              </div>

              <button
                type="button"
                disabled={lines.length === 0 || isTranslating}
                onClick={() =>
                  void handleTranslateCurrentLines(
                    translateTo === "none" ? "km" : translateTo
                  )
                }
                className="px-3 py-1.5 rounded-lg border border-white/10 bg-white/5 hover:bg-white/10 disabled:opacity-40 text-xs text-sky-200 flex items-center gap-1.5 whitespace-nowrap"
              >
                {isTranslating ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Languages className="w-3.5 h-3.5 text-sky-400" />
                )}
                <span>
                  {translateTo === "en"
                    ? "បកប្រែ → EN"
                    : translateTo === "zh"
                    ? "បកប្រែ → 中文"
                    : "បកប្រែ → ខ្មែរ"}
                </span>
              </button>

              <button
                type="button"
                onClick={() => {
                  const defaultSpk: SttSpeaker = speakers[0] || {
                    id: "spk_1",
                    name: "អ្នកនិយាយ ១",
                    color: SPEAKER_PALETTE[0],
                    gender: "female",
                    ageGroup: "adult",
                  };
                  if (speakers.length === 0) setSpeakers([defaultSpk]);
                  const lastEnd =
                    lines.length > 0 ? lines[lines.length - 1].endSec : 0;
                  setLines((prev) => [
                    ...prev,
                    {
                      id: `stt_manual_${Date.now()}`,
                      startSec: Number(lastEnd.toFixed(2)),
                      endSec: Number((lastEnd + 2.5).toFixed(2)),
                      speakerId: defaultSpk.id,
                      speakerName: defaultSpk.name,
                      speakerColor: defaultSpk.color,
                      speakerGender: defaultSpk.gender,
                      speakerAgeGroup: defaultSpk.ageGroup,
                      text: "",
                    },
                  ]);
                }}
                className="px-2.5 py-1.5 rounded-lg border border-white/10 bg-white/5 hover:bg-white/10 text-xs text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                <Plus className="w-3.5 h-3.5 text-amber-400" />
                <span>បន្ថែមជួរ</span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {(["srt", "vtt", "json", "txt", "csv"] as const).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  disabled={lines.length === 0}
                  onClick={() => handleExport(fmt)}
                  className="px-2.5 py-1.5 rounded-lg border border-white/10 bg-white/5 hover:bg-white/10 disabled:opacity-40 text-[11px] font-mono-tabular uppercase text-slate-200 flex items-center gap-1 whitespace-nowrap"
                >
                  <Download className="w-3 h-3 text-amber-400" />
                  <span>{fmt}</span>
                </button>
              ))}

              <button
                type="button"
                disabled={lines.length === 0}
                onClick={() => void handleCopyAll()}
                className="px-2.5 py-1.5 rounded-lg border border-white/10 bg-white/5 hover:bg-white/10 disabled:opacity-40 text-xs text-slate-200 flex items-center gap-1 whitespace-nowrap"
              >
                {copiedFlag ? (
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedFlag ? "បានចម្លង" : "ចម្លង"}</span>
              </button>

              <button
                type="button"
                disabled={lines.length === 0}
                onClick={handleSendTranscriptToStudio}
                className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap"
              >
                <Clapperboard className="w-3.5 h-3.5" />
                <span>បញ្ជូនទៅ Studio កាត់ត</span>
              </button>
            </div>
          </div>

          {/* Editable Timestamped Lines Table */}
          {filteredLines.length === 0 ? (
            <div className="py-14 px-6 text-center space-y-2">
              <FileText className="w-8 h-8 text-slate-600 mx-auto" />
              <div className="text-sm font-medium text-slate-300">
                {isTranscribing
                  ? "កំពុងស្តាប់ និងបំប្លែងសំឡេង..."
                  : "មិនទាន់មានអត្ថបទបំប្លែងនៅឡើយទេ"}
              </div>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                ផ្ទុកឯកសារសំឡេង ឬចុច «ថតសំឡេងផ្ទាល់» ដើម្បីបង្កើតអត្ថបទមាន Timestamp និងបំបែកអ្នកនិយាយដោយស្វ័យប្រវត្តិ (មិនត្រូវការ API Key)។
              </p>
            </div>
          ) : (
            <div className="divide-y divide-white/5 max-h-[540px] overflow-y-auto">
              {filteredLines.map((line, idx) => {
                const isActive =
                  audioPreviewUrl &&
                  currentTime >= line.startSec &&
                  currentTime <= line.endSec;
                return (
                  <div
                    key={line.id}
                    className={`p-3 flex flex-col md:flex-row md:items-start gap-3 transition-colors ${
                      isActive ? "bg-amber-500/10" : "hover:bg-white/[0.02]"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 md:w-52 shrink-0">
                      <span className="text-[11px] font-mono-tabular text-slate-500 w-6">
                        {idx + 1}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleSeekAndPlay(line.startSec)}
                        className="px-2 py-1 rounded bg-[#0B0E14] border border-white/10 hover:border-amber-400/60 text-[11px] font-mono-tabular text-amber-300 flex items-center gap-1 whitespace-nowrap"
                        title="ចាក់ស្តាប់ត្រង់ឃ្លានេះ"
                      >
                        <Play className="w-2.5 h-2.5 fill-current" />
                        <span>
                          {formatTimecode(line.startSec)}–{formatTimecode(line.endSec)}
                        </span>
                      </button>
                    </div>

                    <div className="md:w-40 shrink-0">
                      <select
                        value={line.speakerId}
                        onChange={(e) => {
                          const targetSpk = speakers.find(
                            (s) => s.id === e.target.value
                          );
                          if (!targetSpk) return;
                          setLines((prev) =>
                            prev.map((l) =>
                              l.id === line.id
                                ? {
                                    ...l,
                                    speakerId: targetSpk.id,
                                    speakerName: targetSpk.name,
                                    speakerColor: targetSpk.color,
                                    speakerGender: targetSpk.gender,
                                    speakerAgeGroup: targetSpk.ageGroup,
                                  }
                                : l
                            )
                          );
                        }}
                        style={{ borderColor: `${line.speakerColor}66` }}
                        className="w-full px-2 py-1 rounded bg-[#0B0E14] border text-xs text-white"
                      >
                        {speakers.map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="flex-1 min-w-0 space-y-1.5">
                      <textarea
                        rows={2}
                        value={line.text}
                        onChange={(e) => {
                          const val = e.target.value;
                          setLines((prev) =>
                            prev.map((l) =>
                              l.id === line.id ? { ...l, text: val } : l
                            )
                          );
                        }}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-[#0B0E14] border border-white/10 text-xs text-white resize-none focus:outline-none focus:border-amber-500/60"
                      />
                      {typeof line.translatedText === "string" && (
                        <input
                          type="text"
                          value={line.translatedText}
                          onChange={(e) => {
                            const val = e.target.value;
                            setLines((prev) =>
                              prev.map((l) =>
                                l.id === line.id ? { ...l, translatedText: val } : l
                              )
                            );
                          }}
                          placeholder="អត្ថបទបកប្រែ..."
                          className="w-full px-2.5 py-1 rounded-md bg-[#0B0E14]/70 border border-sky-500/25 text-xs text-sky-200 focus:outline-none focus:border-sky-400"
                        />
                      )}
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setLines((prev) => prev.filter((l) => l.id !== line.id))
                      }
                      className="p-1.5 text-slate-500 hover:text-rose-400 self-end md:self-start shrink-0"
                      title="លុបជួរនេះ"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
