import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import { Plus, Save, Sparkles, Trash2, X } from "lucide-react";
import React, { useEffect, useMemo, useState } from "react";
import { api, isTauriDesktop } from "../lib/ipc";
import {
  AlphaConversion,
  AudioBitDepth,
  AudioNormalizeMode,
  CODEC_LABELS,
  CODEC_SHORT,
  ColorMatrix,
  ColorRange,
  CropRegion,
  HapCodec,
  Preset,
  QualityPreset,
  RenderTask,
  Rotation,
  ScaleFilter,
  TaskSettings,
  UiParamLevel,
} from "../types/hapme";
import {
  AudioLayout,
  AudioRoutingMatrix,
  Button,
  CollapsibleParamGroup,
  CropRegionOverlay,
  InfoBanner,
  MathSpinbox,
  NamingToken,
  NamingTokenEditor,
  PreviewCanvas,
  SelectDropdown,
  TimelineScrubber,
  ToggleSwitch,
} from "./ui";

const NAMING_TOKENS: NamingToken[] = [
  { label: "Source", token: "[src_name]" },
  { label: "Codec", token: "[codec]" },
  { label: "Res", token: "[resolution]" },
  { label: "Chunks", token: "[chunks]" },
  { label: "Crop", token: "[crop_name]" },
  { label: "Date", token: "[date]" },
  { label: "Hour", token: "[hour]" },
];

const CROP_COLORS = [
  "border-crop-1 text-crop-1 bg-crop-1/10",
  "border-crop-2 text-crop-2 bg-crop-2/10",
  "border-crop-3 text-crop-3 bg-crop-3/10",
  "border-crop-4 text-crop-4 bg-crop-4/10",
];

export interface EditTaskModalProps {
  open: boolean;
  tasks: RenderTask[];
  presets: Preset[];
  onClose: () => void;
  onSave: (
    taskIds: string[],
    presetId: string | null,
    settings: TaskSettings,
    isCustomModified: boolean
  ) => Promise<void>;
  onSavePreset: (preset: Preset) => Promise<void>;
}

export const EditTaskModal: React.FC<EditTaskModalProps> = ({
  open,
  tasks,
  presets,
  onClose,
  onSave,
  onSavePreset,
}) => {
  const primary = tasks[0];
  const [uiLevel, setUiLevel] = useState<UiParamLevel>("advanced");
  const [presetId, setPresetId] = useState<string>(primary?.preset_id ?? "builtin-hapq-normal");
  const [draft, setDraft] = useState<TaskSettings | null>(primary ? structuredClone(primary.settings) : null);

  // Collapsible groups
  const [openGroups, setOpenGroups] = useState({
    main: true,
    alpha: false,
    transform: false,
    crop: false,
    scale: false,
    naming: true,
    audioMain: true,
    audioOutputs: true,
  });

  // Preview state
  const [frameIdx, setFrameIdx] = useState(0);
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [loadingFrame, setLoadingFrame] = useState(false);
  const [snapEnabled, setSnapEnabled] = useState(true);
  const [snapMult4, setSnapMult4] = useState(true);
  const [selectedCropIdx, setSelectedCropIdx] = useState<number>(0);
  const [audioLayout, setAudioLayout] = useState<AudioLayout>("stereo");
  const [audioRouting, setAudioRouting] = useState<Record<string, string>>({
    L: "src-0-0",
    R: "src-0-1",
  });
  const [saving, setSaving] = useState(false);
  const [presetNameDraft, setPresetNameDraft] = useState("");
  const [showSavePreset, setShowSavePreset] = useState(false);

  useEffect(() => {
    if (open && primary) {
      setDraft(structuredClone(primary.settings));
      setPresetId(primary.preset_id ?? "builtin-hapq-normal");
      setFrameIdx(primary.settings.in_frame ?? 0);
      setFrameUrl(null);
      setSelectedCropIdx(0);
    }
  }, [open, primary?.id]);

  // Decode live preview frame from Rust backend when scrubbing
  useEffect(() => {
    if (!open || !primary || !isTauriDesktop()) return;
    let cancelled = false;
    setLoadingFrame(true);
    const timer = setTimeout(() => {
      api
        .previewDecodeFrame(primary.id, frameIdx, 960)
        .then((res) => {
          if (!cancelled) {
            setFrameUrl(res.data_url);
            setLoadingFrame(false);
          }
        })
        .catch(() => {
          if (!cancelled) setLoadingFrame(false);
        });
    }, 60);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [open, primary?.id, frameIdx]);

  const toggleAllGroups = (next: boolean) => {
    setOpenGroups({
      main: next,
      alpha: next,
      transform: next,
      crop: next,
      scale: next,
      naming: next,
      audioMain: next,
      audioOutputs: next,
    });
  };

  const previewOutputs = useMemo(() => {
    if (!primary || !draft) return [];
    const stem = primary.filename.replace(/\.[^.]+$/, "");
    const w = draft.scale?.width ?? primary.probe.width;
    const h = draft.scale?.height ?? primary.probe.height;
    const crops = draft.crops.length > 0 ? draft.crops : [{ name: "", x: 0, y: 0, width: w, height: h, output_path: null }];
    return crops.map((c, idx) => {
      let n = draft.naming.pattern
        .replace(/\[src_name\]/g, stem)
        .replace(/\[codec\]/g, CODEC_SHORT[draft.codec])
        .replace(/\[width\]/g, String(c.width))
        .replace(/\[height\]/g, String(c.height))
        .replace(/\[resolution\]/g, `${c.width}x${c.height}`)
        .replace(/\[chunks\]/g, `c${draft.chunks}`)
        .replace(/\[crop_name\]/g, c.name)
        .replace(/\[crop_index\]/g, String(idx + 1).padStart(2, "0"))
        .replace(/\[date\]/g, "20261217")
        .replace(/\[hour\]/g, "120000");
      if (draft.naming.replace_from) {
        n = n.split(draft.naming.replace_from).join(draft.naming.replace_to);
      }
      return `${n.replace(/_+$/, "")}.mov`;
    });
  }, [primary, draft]);

  if (!primary || !draft) return null;

  const fps =
    primary.probe.fps_den > 0 ? primary.probe.fps_num / primary.probe.fps_den : 30;
  const totalFrames = Math.max(1, primary.probe.frame_count);
  const inFrame = draft.in_frame ?? 0;
  const outFrame = draft.out_frame ?? Math.max(0, totalFrames - 1);

  const effWidth = draft.scale?.width ?? (draft.crops[0]?.width ?? primary.probe.width);
  const effHeight = draft.scale?.height ?? (draft.crops[0]?.height ?? primary.probe.height);
  const nonMult4 = effWidth % 4 !== 0 || effHeight % 4 !== 0;

  const cropOverlays: CropRegionOverlay[] = draft.crops.map((c, idx) => ({
    id: String(idx),
    name: c.name || `Crop${String(idx + 1).padStart(2, "0")}`,
    xPct: (c.x / Math.max(1, primary.probe.width)) * 100,
    yPct: (c.y / Math.max(1, primary.probe.height)) * 100,
    wPct: (c.width / Math.max(1, primary.probe.width)) * 100,
    hPct: (c.height / Math.max(1, primary.probe.height)) * 100,
    colorClass: CROP_COLORS[idx % CROP_COLORS.length],
    selected: idx === selectedCropIdx,
  }));

  const applyPresetToDraft = (id: string) => {
    setPresetId(id);
    const p = presets.find((x) => x.id === id);
    if (!p) return;
    setDraft((prev) =>
      prev
        ? {
            ...prev,
            codec: p.codec,
            quality: p.quality,
            snappy: p.snappy,
            chunks: p.chunks,
            smart_render: p.smart_render,
            alpha_conversion: p.alpha_conversion,
            audio: structuredClone(p.audio),
            naming: structuredClone(p.naming),
          }
        : prev
    );
  };

  const addCropRegion = () => {
    const idx = draft.crops.length + 1;
    const cw = Math.floor(primary.probe.width / 2) & ~3;
    const ch = primary.probe.height & ~3;
    const cx = idx === 1 ? 0 : Math.min(primary.probe.width - cw, cw) & ~3;
    const next: CropRegion = {
      name: `Crop${String(idx).padStart(2, "0")}`,
      x: cx,
      y: 0,
      width: Math.max(4, cw),
      height: Math.max(4, ch),
      output_path: null,
    };
    setDraft({
      ...draft,
      crops: [...draft.crops, next],
      naming:
        draft.crops.length === 1 && !draft.naming.pattern.includes("[crop_name]")
          ? { ...draft.naming, pattern: `${draft.naming.pattern}_[crop_name]` }
          : draft.naming,
    });
    setSelectedCropIdx(draft.crops.length);
  };

  const handleAutoCrop = async () => {
    if (!isTauriDesktop()) return;
    try {
      const rect = await api.cropAutoDetect(primary.id, snapMult4);
      setDraft({
        ...draft,
        crops: [
          {
            name: "AutoCrop",
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            output_path: null,
          },
        ],
      });
      setSelectedCropIdx(0);
    } catch {
      // Ignore if probe has no alpha
    }
  };

  const handleCommit = async () => {
    setSaving(true);
    try {
      await onSave(
        tasks.map((t) => t.id),
        presetId,
        draft,
        true
      );
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const handleSaveNewPreset = async () => {
    if (!presetNameDraft.trim()) return;
    const newPreset: Preset = {
      id: "",
      name: presetNameDraft.trim(),
      is_builtin: false,
      ui_level_hint: uiLevel,
      codec: draft.codec,
      quality: draft.quality,
      snappy: draft.snappy,
      chunks: draft.chunks,
      smart_render: draft.smart_render,
      alpha_conversion: draft.alpha_conversion,
      audio: structuredClone(draft.audio),
      naming: structuredClone(draft.naming),
    };
    await onSavePreset(newPreset);
    setPresetNameDraft("");
    setShowSavePreset(false);
  };

  const audioChannels =
    primary.probe.audio_streams.length > 0
      ? primary.probe.audio_streams.flatMap((s, sIdx) =>
          Array.from({ length: Math.min(8, s.channels) }, (_, ch) => ({
            id: `src-${sIdx}-${ch}`,
            fileLabel: primary.filename,
            trackLabel: `Track ${sIdx + 1} (${s.codec})`,
            channelLabel: `Ch ${ch + 1}`,
          }))
        )
      : [
          {
            id: "src-0-0",
            fileLabel: primary.filename,
            trackLabel: "No embedded audio",
            channelLabel: "—",
            silent: true,
          },
        ];

  return (
    <Dialog.Root open={open} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg/80 backdrop-blur-xs" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 flex h-[88vh] w-[94vw] max-w-[1280px] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-lg border border-border bg-surface shadow-modal">
          {/* Header */}
          <div className="flex items-center justify-between border-b border-border bg-surface-elevated px-4 py-2.5">
            <div className="flex items-center gap-3">
              <Dialog.Title className="text-sm font-semibold text-text">
                {tasks.length === 1
                  ? `Edit Task — ${primary.filename}`
                  : `Batch Edit (${tasks.length} tasks selected)`}
              </Dialog.Title>
              <span className="rounded-pill border border-border bg-surface-inset px-2 py-0.5 font-mono text-2xs text-text-muted">
                {primary.probe.width}×{primary.probe.height} @ {fps.toFixed(2)} fps
              </span>
            </div>

            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5">
                <span className="text-xs text-text-muted">UI Level</span>
                <SelectDropdown
                  ariaLabel="UI parameter complexity level"
                  size="sm"
                  value={uiLevel}
                  onValueChange={(v) => setUiLevel(v as UiParamLevel)}
                  options={[
                    { value: "basic", label: "Basic" },
                    { value: "advanced", label: "Advanced" },
                    { value: "expert", label: "Expert" },
                  ]}
                  className="w-28"
                />
              </div>
              <Button
                variant="ghost"
                size="sm"
                aria-label="Close editor"
                onClick={onClose}
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          </div>

          {/* Two-pane workspace */}
          <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[1.15fr_1fr]">
            {/* LEFT PANE: Preview + Source Infos / Audio Mapping / Interpretation */}
            <div className="flex min-h-0 flex-col border-r border-border bg-bg/50">
              <Tabs.Root defaultValue="preview" className="flex min-h-0 flex-1 flex-col">
                <Tabs.List className="flex flex-wrap gap-0.5 border-b border-[var(--td-divider)] bg-[var(--td-surface-alt)] px-2 pt-1.5">
                  <Tabs.Trigger
                    value="preview"
                    className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
                  >
                    Preview & Crop
                  </Tabs.Trigger>
                  <Tabs.Trigger
                    value="source"
                    className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
                  >
                    Source Infos & Audio Routing
                  </Tabs.Trigger>
                </Tabs.List>

                <Tabs.Content
                  value="preview"
                  className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3"
                >
                  <PreviewCanvas
                    sourceLabel={primary.filename}
                    resolutionLabel={`${primary.probe.width}×${primary.probe.height} (${primary.probe.video_codec})`}
                    frameDataUrl={frameUrl}
                    loadingFrame={loadingFrame}
                    crops={cropOverlays}
                    snapEnabled={snapEnabled}
                    snapMult4Enabled={snapMult4}
                    onToggleSnap={() => setSnapEnabled((v) => !v)}
                    onToggleSnapMult4={() => setSnapMult4((v) => !v)}
                    onSnapshot={() => api.previewSnapshot(primary.id, frameIdx)}
                    onSelectCrop={(id) => setSelectedCropIdx(Number(id))}
                  />
                  <TimelineScrubber
                    currentFrame={frameIdx}
                    totalFrames={totalFrames}
                    fps={fps}
                    inFrame={inFrame}
                    outFrame={outFrame}
                    onSeek={setFrameIdx}
                    onSetIn={(f) =>
                      setDraft({
                        ...draft,
                        in_frame: Math.min(f, Math.max(0, outFrame - 1)),
                      })
                    }
                    onSetOut={(f) =>
                      setDraft({
                        ...draft,
                        out_frame: Math.max(f, inFrame + 1),
                      })
                    }
                  />
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-border bg-surface-elevated px-3 py-2 text-xs">
                    <span className="text-text-muted">
                      Active range:{" "}
                      <span className="font-mono text-text">
                        {outFrame - inFrame + 1} frames
                      </span>{" "}
                      ({((outFrame - inFrame + 1) / fps).toFixed(2)}s)
                    </span>
                    <div className="flex items-center gap-2">
                      {primary.probe.has_alpha && (
                        <Button variant="secondary" size="sm" onClick={handleAutoCrop}>
                          <Sparkles className="h-3.5 w-3.5" />
                          Auto-Crop Alpha
                        </Button>
                      )}
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          setDraft({ ...draft, in_frame: null, out_frame: null })
                        }
                      >
                        Reset Trim
                      </Button>
                    </div>
                  </div>
                </Tabs.Content>

                <Tabs.Content
                  value="source"
                  className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-3"
                >
                  {/* Source Metadata */}
                  <div className="rounded-sm border border-border bg-surface-elevated p-3">
                    <h3 className="mb-2 text-xs font-semibold text-text">Source Properties</h3>
                    <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
                      <dt className="text-text-muted">Codec</dt>
                      <dd className="font-mono text-text">{primary.probe.video_codec}</dd>
                      <dt className="text-text-muted">Pixel Format</dt>
                      <dd className="font-mono text-text">
                        {primary.probe.pix_fmt} {primary.probe.has_alpha ? "(Alpha)" : "(Opaque)"}
                      </dd>
                      <dt className="text-text-muted">Resolution</dt>
                      <dd className="font-mono text-text">
                        {primary.probe.width} × {primary.probe.height}
                      </dd>
                      <dt className="text-text-muted">Frame Rate</dt>
                      <dd className="font-mono text-text">
                        {fps.toFixed(3)} fps ({primary.probe.fps_num}/{primary.probe.fps_den})
                      </dd>
                      <dt className="text-text-muted">Frames / Duration</dt>
                      <dd className="font-mono text-text">
                        {primary.probe.frame_count} frames ({primary.probe.duration_sec.toFixed(2)}s)
                      </dd>
                      <dt className="text-text-muted">Color Space</dt>
                      <dd className="font-mono text-text">
                        {primary.probe.color_matrix.toUpperCase()} / {primary.probe.color_range}
                      </dd>
                    </dl>
                  </div>

                  {/* Source Interpretation Overrides */}
                  <div className="space-y-2.5 rounded-sm border border-border bg-surface-elevated p-3">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-semibold text-text">Source Interpretation</h3>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          setDraft({
                            ...draft,
                            color_matrix: null,
                            color_range: null,
                            override_fps: null,
                          })
                        }
                      >
                        Reset
                      </Button>
                    </div>
                    <div className="grid grid-cols-2 gap-2.5">
                      <label className="space-y-1 text-xs text-text-muted">
                        <span>YUV Matrix</span>
                        <SelectDropdown
                          ariaLabel="Source YUV color matrix"
                          value={draft.color_matrix ?? primary.probe.color_matrix}
                          onValueChange={(v) =>
                            setDraft({ ...draft, color_matrix: v as ColorMatrix })
                          }
                          options={[
                            { value: "bt709", label: "BT.709 (HD / 4K)" },
                            { value: "bt601", label: "BT.601 (SD / Legacy)" },
                          ]}
                        />
                      </label>
                      <label className="space-y-1 text-xs text-text-muted">
                        <span>Video Range</span>
                        <SelectDropdown
                          ariaLabel="Source YUV video range"
                          value={draft.color_range ?? primary.probe.color_range}
                          onValueChange={(v) =>
                            setDraft({ ...draft, color_range: v as ColorRange })
                          }
                          options={[
                            { value: "limited", label: "Limited (16–235 TV)" },
                            { value: "full", label: "Full (0–255 PC)" },
                          ]}
                        />
                      </label>
                    </div>
                  </div>

                  {/* Audio Routing Matrix */}
                  <div className="rounded-sm border border-border bg-surface-elevated p-3">
                    <h3 className="mb-2 text-xs font-semibold text-text">Audio Channel Mapping</h3>
                    <AudioRoutingMatrix
                      layout={audioLayout}
                      onLayoutChange={(lay) => {
                        setAudioLayout(lay);
                        const chMap: Record<AudioLayout, number> = {
                          mono: 1,
                          stereo: 2,
                          dual_stereo: 4,
                          "5.1": 6,
                          "7.1": 8,
                        };
                        setDraft({
                          ...draft,
                          audio: { ...draft.audio, channels: chMap[lay] },
                        });
                      }}
                      channels={audioChannels}
                      routing={audioRouting}
                      onRoute={(slot, srcId) =>
                        setAudioRouting((prev) => ({ ...prev, [slot]: srcId }))
                      }
                    />
                  </div>
                </Tabs.Content>
              </Tabs.Root>
            </div>

            {/* RIGHT PANE: Video & Audio Parameters */}
            <div className="flex min-h-0 flex-col bg-surface">
              {/* Preset Bar */}
              <div className="flex items-center gap-2 border-b border-border bg-surface-elevated px-3 py-2">
                <span className="text-xs font-medium text-text-muted">Preset</span>
                <SelectDropdown
                  ariaLabel="Encoding preset"
                  value={presetId}
                  onValueChange={applyPresetToDraft}
                  options={presets.map((p) => ({ value: p.id, label: p.name }))}
                  className="flex-1"
                />
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setShowSavePreset((v) => !v)}
                >
                  <Save className="h-3.5 w-3.5" />
                  Save
                </Button>
              </div>

              {showSavePreset && (
                <div className="flex items-center gap-2 border-b border-border bg-surface-inset px-3 py-2">
                  <input
                    type="text"
                    placeholder="New preset name..."
                    value={presetNameDraft}
                    onChange={(e) => setPresetNameDraft(e.target.value)}
                    className="h-[26px] flex-1 rounded-sm border border-border-input bg-bg px-2 text-xs text-text focus:border-accent focus:outline-none"
                  />
                  <Button variant="primary" size="sm" onClick={handleSaveNewPreset}>
                    Confirm
                  </Button>
                </div>
              )}

              <Tabs.Root defaultValue="video" className="flex min-h-0 flex-1 flex-col">
                <Tabs.List className="flex flex-wrap gap-0.5 border-b border-[var(--td-divider)] bg-[var(--td-surface-alt)] px-2 pt-1.5">
                  <Tabs.Trigger
                    value="video"
                    className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
                  >
                    Video
                  </Tabs.Trigger>
                  <Tabs.Trigger
                    value="audio"
                    className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
                  >
                    Audio
                  </Tabs.Trigger>
                </Tabs.List>

                {/* VIDEO TAB */}
                <Tabs.Content value="video" className="min-h-0 flex-1 overflow-y-auto">
                  {nonMult4 && !draft.stretch_to_mult_4 && (
                    <div className="p-2.5">
                      <InfoBanner variant="warning">
                        <strong>Output {effWidth}×{effHeight} is not a multiple of 4.</strong>{" "}
                        DXT/BC7 blocks require 4×4 alignment — enable Stretch to mult-4 or snap crop dimensions.
                      </InfoBanner>
                    </div>
                  )}

                  {/* Main Params */}
                  <CollapsibleParamGroup
                    title="Main params"
                    open={openGroups.main}
                    onOpenChange={(o) => setOpenGroups((g) => ({ ...g, main: o }))}
                    onToggleAll={toggleAllGroups}
                  >
                    <div className="grid grid-cols-[120px_1fr] items-center gap-y-2.5 text-xs">
                      <span className="text-text-muted">HAP Codec</span>
                      <SelectDropdown
                        ariaLabel="HAP Codec"
                        value={draft.codec}
                        onValueChange={(v) => setDraft({ ...draft, codec: v as HapCodec })}
                        options={(Object.keys(CODEC_LABELS) as HapCodec[]).map((k) => ({
                          value: k,
                          label: CODEC_LABELS[k],
                        }))}
                      />

                      <span className="text-text-muted">Speed / Quality</span>
                      <SelectDropdown
                        ariaLabel="Compression speed vs quality"
                        value={draft.quality}
                        onValueChange={(v) =>
                          setDraft({ ...draft, quality: v as QualityPreset })
                        }
                        options={[
                          { value: "fast", label: "Fast (Maximum GPU FPS)" },
                          { value: "normal", label: "Normal (Balanced Studio)" },
                          { value: "slow", label: "Slow (Cluster-Fit / Master Quality)" },
                        ]}
                      />

                      <span className="text-text-muted">Snappy Compression</span>
                      <ToggleSwitch
                        checked={draft.snappy}
                        onCheckedChange={(v) => setDraft({ ...draft, snappy: v })}
                        label={draft.snappy ? "Enabled (Multi-chunk)" : "Disabled (Raw DXT/BC7)"}
                      />

                      <span className="text-text-muted">Chunks (1–64)</span>
                      <MathSpinbox
                        ariaLabel="HAP chunk count"
                        value={draft.chunks}
                        min={1}
                        max={64}
                        step={1}
                        onChange={(v) => setDraft({ ...draft, chunks: v })}
                      />

                      {uiLevel !== "basic" && (
                        <>
                          <span className="text-text-muted">Smart Rendering</span>
                          <ToggleSwitch
                            checked={draft.smart_render}
                            onCheckedChange={(v) => setDraft({ ...draft, smart_render: v })}
                            label="Lossless HAP remux / re-chunk / 4px tile crop"
                          />
                        </>
                      )}
                    </div>
                  </CollapsibleParamGroup>

                  {/* Alpha Conversion */}
                  {uiLevel !== "basic" && (
                    <CollapsibleParamGroup
                      title="Alpha conversion"
                      open={openGroups.alpha}
                      onOpenChange={(o) => setOpenGroups((g) => ({ ...g, alpha: o }))}
                      onToggleAll={toggleAllGroups}
                      modified={draft.alpha_conversion !== "preserve"}
                    >
                      <div className="grid grid-cols-[120px_1fr] items-center gap-2 text-xs">
                        <span className="text-text-muted">Alpha Mode</span>
                        <SelectDropdown
                          ariaLabel="Alpha conversion mode"
                          value={draft.alpha_conversion}
                          onValueChange={(v) =>
                            setDraft({ ...draft, alpha_conversion: v as AlphaConversion })
                          }
                          options={[
                            { value: "preserve", label: "Preserve source alpha" },
                            { value: "discard", label: "Discard alpha (fill opaque)" },
                            {
                              value: "straight_to_premultiplied",
                              label: "Straight -> Premultiplied",
                            },
                            {
                              value: "premultiplied_to_straight",
                              label: "Premultiplied -> Straight",
                            },
                          ]}
                        />
                      </div>
                    </CollapsibleParamGroup>
                  )}

                  {/* Transform */}
                  {uiLevel !== "basic" && (
                    <CollapsibleParamGroup
                      title="Transform"
                      open={openGroups.transform}
                      onOpenChange={(o) => setOpenGroups((g) => ({ ...g, transform: o }))}
                      onToggleAll={toggleAllGroups}
                      modified={
                        draft.transform.rotation !== "deg0" ||
                        draft.transform.flip_horizontal ||
                        draft.transform.flip_vertical
                      }
                    >
                      <div className="grid grid-cols-[120px_1fr] items-center gap-y-2 text-xs">
                        <span className="text-text-muted">Rotate</span>
                        <SelectDropdown
                          ariaLabel="Rotate video"
                          value={draft.transform.rotation}
                          onValueChange={(v) =>
                            setDraft({
                              ...draft,
                              transform: { ...draft.transform, rotation: v as Rotation },
                            })
                          }
                          options={[
                            { value: "deg0", label: "0° (None)" },
                            { value: "deg90", label: "90° Clockwise" },
                            { value: "deg180", label: "180°" },
                            { value: "deg270", label: "270° Clockwise" },
                          ]}
                        />
                        <span className="text-text-muted">Flip</span>
                        <div className="flex items-center gap-4">
                          <ToggleSwitch
                            checked={draft.transform.flip_horizontal}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                transform: { ...draft.transform, flip_horizontal: v },
                              })
                            }
                            label="Horizontal"
                          />
                          <ToggleSwitch
                            checked={draft.transform.flip_vertical}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                transform: { ...draft.transform, flip_vertical: v },
                              })
                            }
                            label="Vertical"
                          />
                        </div>
                      </div>
                    </CollapsibleParamGroup>
                  )}

                  {/* Crop / Multicrop */}
                  {uiLevel !== "basic" && (
                    <CollapsibleParamGroup
                      title={`Crop / Multicrop (${draft.crops.length})`}
                      open={openGroups.crop}
                      onOpenChange={(o) => setOpenGroups((g) => ({ ...g, crop: o }))}
                      onToggleAll={toggleAllGroups}
                      modified={draft.crops.length > 0}
                      onReset={() => setDraft({ ...draft, crops: [] })}
                    >
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs text-text-muted">
                            Single-pass GPU multicrop outputs
                          </span>
                          <Button variant="secondary" size="sm" onClick={addCropRegion}>
                            <Plus className="h-3.5 w-3.5" />
                            Add Crop Region
                          </Button>
                        </div>

                        {draft.crops.map((crop, idx) => (
                          <div
                            key={idx}
                            className="space-y-2 rounded-sm border border-border bg-surface-elevated p-2"
                          >
                            <div className="flex items-center gap-2">
                              <input
                                type="text"
                                value={crop.name}
                                aria-label={`Crop ${idx + 1} name`}
                                onChange={(e) => {
                                  const next = [...draft.crops];
                                  next[idx] = { ...crop, name: e.target.value };
                                  setDraft({ ...draft, crops: next });
                                }}
                                className="h-[26px] flex-1 rounded-sm border border-border-input bg-surface-inset px-2 font-mono text-xs text-text focus:border-accent focus:outline-none"
                              />
                              <Button
                                variant="ghost"
                                size="sm"
                                aria-label="Remove crop"
                                onClick={() =>
                                  setDraft({
                                    ...draft,
                                    crops: draft.crops.filter((_, i) => i !== idx),
                                  })
                                }
                              >
                                <Trash2 className="h-3.5 w-3.5 text-danger" />
                              </Button>
                            </div>
                            <div className="grid grid-cols-4 gap-2 text-2xs text-text-muted">
                              <div>
                                <span>X</span>
                                <MathSpinbox
                                  ariaLabel="Crop X"
                                  value={crop.x}
                                  min={0}
                                  max={primary.probe.width - 4}
                                  step={snapMult4 ? 4 : 1}
                                  onChange={(v) => {
                                    const next = [...draft.crops];
                                    next[idx] = { ...crop, x: snapMult4 ? v & ~3 : v };
                                    setDraft({ ...draft, crops: next });
                                  }}
                                />
                              </div>
                              <div>
                                <span>Y</span>
                                <MathSpinbox
                                  ariaLabel="Crop Y"
                                  value={crop.y}
                                  min={0}
                                  max={primary.probe.height - 4}
                                  step={snapMult4 ? 4 : 1}
                                  onChange={(v) => {
                                    const next = [...draft.crops];
                                    next[idx] = { ...crop, y: snapMult4 ? v & ~3 : v };
                                    setDraft({ ...draft, crops: next });
                                  }}
                                />
                              </div>
                              <div>
                                <span>Width</span>
                                <MathSpinbox
                                  ariaLabel="Crop Width"
                                  value={crop.width}
                                  min={4}
                                  max={primary.probe.width}
                                  step={snapMult4 ? 4 : 1}
                                  onChange={(v) => {
                                    const next = [...draft.crops];
                                    next[idx] = { ...crop, width: snapMult4 ? Math.max(4, v & ~3) : v };
                                    setDraft({ ...draft, crops: next });
                                  }}
                                />
                              </div>
                              <div>
                                <span>Height</span>
                                <MathSpinbox
                                  ariaLabel="Crop Height"
                                  value={crop.height}
                                  min={4}
                                  max={primary.probe.height}
                                  step={snapMult4 ? 4 : 1}
                                  onChange={(v) => {
                                    const next = [...draft.crops];
                                    next[idx] = { ...crop, height: snapMult4 ? Math.max(4, v & ~3) : v };
                                    setDraft({ ...draft, crops: next });
                                  }}
                                />
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </CollapsibleParamGroup>
                  )}

                  {/* Scale */}
                  {uiLevel !== "basic" && (
                    <CollapsibleParamGroup
                      title="Scale"
                      open={openGroups.scale}
                      onOpenChange={(o) => setOpenGroups((g) => ({ ...g, scale: o }))}
                      onToggleAll={toggleAllGroups}
                      modified={draft.scale !== null || draft.stretch_to_mult_4}
                      onReset={() =>
                        setDraft({ ...draft, scale: null, stretch_to_mult_4: false })
                      }
                    >
                      <div className="space-y-2.5 text-xs">
                        <div className="flex flex-wrap gap-1.5">
                          <Button
                            variant={draft.scale === null ? "primary" : "secondary"}
                            size="sm"
                            onClick={() => setDraft({ ...draft, scale: null })}
                          >
                            Match Source
                          </Button>
                          {[
                            { label: "Half (1/2)", div: 2 },
                            { label: "Quarter (1/4)", div: 4 },
                          ].map((opt) => (
                            <Button
                              key={opt.label}
                              variant="secondary"
                              size="sm"
                              onClick={() =>
                                setDraft({
                                  ...draft,
                                  scale: {
                                    width: Math.max(4, Math.floor(primary.probe.width / opt.div) & ~3),
                                    height: Math.max(4, Math.floor(primary.probe.height / opt.div) & ~3),
                                    filter: draft.scale?.filter ?? "bicubic",
                                  },
                                })
                              }
                            >
                              {opt.label}
                            </Button>
                          ))}
                        </div>

                        {draft.scale && (
                          <div className="grid grid-cols-3 gap-2">
                            <div>
                              <span className="text-2xs text-text-muted">Width (px)</span>
                              <MathSpinbox
                                ariaLabel="Target scale width"
                                value={draft.scale.width}
                                min={4}
                                max={16384}
                                step={4}
                                onChange={(v) =>
                                  setDraft({
                                    ...draft,
                                    scale: { ...draft.scale!, width: v },
                                  })
                                }
                              />
                            </div>
                            <div>
                              <span className="text-2xs text-text-muted">Height (px)</span>
                              <MathSpinbox
                                ariaLabel="Target scale height"
                                value={draft.scale.height}
                                min={4}
                                max={16384}
                                step={4}
                                onChange={(v) =>
                                  setDraft({
                                    ...draft,
                                    scale: { ...draft.scale!, height: v },
                                  })
                                }
                              />
                            </div>
                            <div>
                              <span className="text-2xs text-text-muted">Filter</span>
                              <SelectDropdown
                                ariaLabel="Scaling filter"
                                value={draft.scale.filter}
                                onValueChange={(v) =>
                                  setDraft({
                                    ...draft,
                                    scale: { ...draft.scale!, filter: v as ScaleFilter },
                                  })
                                }
                                options={[
                                  { value: "bilinear", label: "Bilinear" },
                                  { value: "bicubic", label: "Bicubic" },
                                  { value: "lanczos", label: "Lanczos" },
                                ]}
                              />
                            </div>
                          </div>
                        )}

                        <ToggleSwitch
                          checked={draft.stretch_to_mult_4}
                          onCheckedChange={(v) => setDraft({ ...draft, stretch_to_mult_4: v })}
                          label="Stretch to multiple of 4 (media-server safe)"
                        />
                      </div>
                    </CollapsibleParamGroup>
                  )}

                  {/* Naming */}
                  <CollapsibleParamGroup
                    title="Naming & Output"
                    open={openGroups.naming}
                    onOpenChange={(o) => setOpenGroups((g) => ({ ...g, naming: o }))}
                    onToggleAll={toggleAllGroups}
                  >
                    <div className="space-y-3 text-xs">
                      <NamingTokenEditor
                        pattern={draft.naming.pattern}
                        onPatternChange={(pattern) =>
                          setDraft({ ...draft, naming: { ...draft.naming, pattern } })
                        }
                        tokens={NAMING_TOKENS}
                        previewOutputs={previewOutputs}
                      />

                      {uiLevel === "expert" && (
                        <div className="grid grid-cols-2 gap-2">
                          <label className="space-y-1 text-2xs text-text-muted">
                            <span>Replace text</span>
                            <input
                              type="text"
                              value={draft.naming.replace_from}
                              onChange={(e) =>
                                setDraft({
                                  ...draft,
                                  naming: { ...draft.naming, replace_from: e.target.value },
                                })
                              }
                              className="h-[26px] w-full rounded-sm border border-border-input bg-surface-inset px-2 font-mono text-xs text-text focus:border-accent focus:outline-none"
                            />
                          </label>
                          <label className="space-y-1 text-2xs text-text-muted">
                            <span>With</span>
                            <input
                              type="text"
                              value={draft.naming.replace_to}
                              onChange={(e) =>
                                setDraft({
                                  ...draft,
                                  naming: { ...draft.naming, replace_to: e.target.value },
                                })
                              }
                              className="h-[26px] w-full rounded-sm border border-border-input bg-surface-inset px-2 font-mono text-xs text-text focus:border-accent focus:outline-none"
                            />
                          </label>
                        </div>
                      )}
                    </div>
                  </CollapsibleParamGroup>
                </Tabs.Content>

                {/* AUDIO TAB */}
                <Tabs.Content value="audio" className="min-h-0 flex-1 overflow-y-auto">
                  <div className="border-b border-border bg-surface-elevated px-3 py-2.5">
                    <ToggleSwitch
                      checked={draft.audio.enabled}
                      onCheckedChange={(v) =>
                        setDraft({ ...draft, audio: { ...draft.audio, enabled: v } })
                      }
                      label="Enable Audio Export"
                    />
                  </div>

                  {draft.audio.enabled && (
                    <>
                      <CollapsibleParamGroup
                        title="Main audio params"
                        open={openGroups.audioMain}
                        onOpenChange={(o) => setOpenGroups((g) => ({ ...g, audioMain: o }))}
                      >
                        <div className="grid grid-cols-[130px_1fr] items-center gap-y-2.5 text-xs">
                          <span className="text-text-muted">Sample Rate</span>
                          <SelectDropdown
                            ariaLabel="Audio sample rate"
                            value={String(draft.audio.sample_rate)}
                            onValueChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, sample_rate: Number(v) },
                              })
                            }
                            options={[
                              { value: "44100", label: "44.1 kHz" },
                              { value: "48000", label: "48 kHz (Broadcast)" },
                              { value: "96000", label: "96 kHz (Studio)" },
                            ]}
                          />

                          <span className="text-text-muted">Bit Depth</span>
                          <SelectDropdown
                            ariaLabel="Audio bit depth"
                            value={draft.audio.bit_depth}
                            onValueChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, bit_depth: v as AudioBitDepth },
                              })
                            }
                            options={[
                              { value: "pcm16", label: "16-bit Signed PCM" },
                              { value: "pcm24", label: "24-bit Signed PCM" },
                              { value: "float32", label: "32-bit IEEE Float" },
                            ]}
                          />

                          <span className="text-text-muted">Gain (dB)</span>
                          <MathSpinbox
                            ariaLabel="Audio gain in dB"
                            value={draft.audio.gain_db}
                            min={-48}
                            max={24}
                            step={0.5}
                            integer={false}
                            suffix="dB"
                            onChange={(v) =>
                              setDraft({ ...draft, audio: { ...draft.audio, gain_db: v } })
                            }
                          />

                          <span className="text-text-muted">Normalization</span>
                          <SelectDropdown
                            ariaLabel="Audio normalization mode"
                            value={draft.audio.normalize_mode ?? "none"}
                            onValueChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: {
                                  ...draft.audio,
                                  normalize_mode:
                                    v === "none" ? null : (v as AudioNormalizeMode),
                                },
                              })
                            }
                            options={[
                              { value: "none", label: "Off" },
                              { value: "true_peak", label: "True Peak Limiter (-1 dBTP)" },
                              {
                                value: "integrated_loudness",
                                label: "EBU R128 Integrated Loudness",
                              },
                            ]}
                          />

                          <span className="text-text-muted">Silent Tracks</span>
                          <ToggleSwitch
                            checked={draft.audio.remove_silent_tracks}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, remove_silent_tracks: v },
                              })
                            }
                            label="Auto-remove silent audio tracks"
                          />
                        </div>
                      </CollapsibleParamGroup>

                      <CollapsibleParamGroup
                        title="Outputs"
                        open={openGroups.audioOutputs}
                        onOpenChange={(o) => setOpenGroups((g) => ({ ...g, audioOutputs: o }))}
                      >
                        <div className="space-y-2.5 text-xs">
                          <ToggleSwitch
                            checked={draft.audio.embed_in_mov}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, embed_in_mov: v },
                              })
                            }
                            label="Embed uncompressed PCM inside .mov"
                          />
                          <ToggleSwitch
                            checked={draft.audio.write_wav}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, write_wav: v },
                              })
                            }
                            label="Write separate interleaved .wav file"
                          />
                          <ToggleSwitch
                            checked={draft.audio.write_multi_mono_wav}
                            onCheckedChange={(v) =>
                              setDraft({
                                ...draft,
                                audio: { ...draft.audio, write_multi_mono_wav: v },
                              })
                            }
                            label="Write multi-mono .wav files (_ch01, _ch02...)"
                          />
                        </div>
                      </CollapsibleParamGroup>
                    </>
                  )}
                </Tabs.Content>
              </Tabs.Root>
            </div>
          </div>

          {/* Footer */}
          <div className="flex items-center justify-between border-t border-border bg-surface-elevated px-4 py-2.5">
            <span className="font-mono text-2xs text-text-muted">
              Output: {previewOutputs[0] ?? "—"}
              {previewOutputs.length > 1 ? ` (+${previewOutputs.length - 1} crops)` : ""}
            </span>
            <div className="flex items-center gap-2">
              <Button variant="secondary" size="md" onClick={onClose}>
                Cancel
              </Button>
              <Button variant="primary" size="md" loading={saving} onClick={handleCommit}>
                Save Changes
              </Button>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
};
