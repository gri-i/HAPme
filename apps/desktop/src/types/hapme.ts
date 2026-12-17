export type HapCodec =
  | "hap"
  | "hap_alpha"
  | "hap_q"
  | "hap_q_alpha"
  | "hap_alpha_only"
  | "hap_r";

export type QualityPreset = "fast" | "normal" | "slow";

export type AlphaConversion =
  | "preserve"
  | "discard"
  | "straight_to_premultiplied"
  | "premultiplied_to_straight";

export type ScaleFilter = "bilinear" | "bicubic" | "lanczos";
export type Rotation = "deg0" | "deg90" | "deg180" | "deg270";
export type ColorMatrix = "bt709" | "bt601";
export type ColorRange = "limited" | "full";
export type AudioBitDepth = "pcm16" | "pcm24" | "float32";
export type AudioNormalizeMode = "true_peak" | "integrated_loudness";
export type ComputeBackend = "auto_gpu" | "cpu_fallback";
export type UiParamLevel = "basic" | "advanced" | "expert";

export interface TransformConfig {
  rotation: Rotation;
  flip_horizontal: boolean;
  flip_vertical: boolean;
}

export interface CropRegion {
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  output_path: string | null;
}

export interface ScaleConfig {
  width: number;
  height: number;
  filter: ScaleFilter;
}

export interface AudioConfig {
  enabled: boolean;
  embed_in_mov: boolean;
  write_wav: boolean;
  write_multi_mono_wav: boolean;
  sample_rate: number;
  bit_depth: AudioBitDepth;
  channels: number;
  gain_db: number;
  normalize_mode: AudioNormalizeMode | null;
  normalize_target_db: number;
  remove_silent_tracks: boolean;
  external_wav_path: string | null;
}

export interface NamingConfig {
  use_source_folder: boolean;
  target_folder: string | null;
  retain_parent_folders: number;
  pattern: string;
  replace_from: string;
  replace_to: string;
  keep_versioning_at_end: boolean;
}

export interface TaskSettings {
  codec: HapCodec;
  quality: QualityPreset;
  snappy: boolean;
  chunks: number;
  smart_render: boolean;
  alpha_conversion: AlphaConversion;
  transform: TransformConfig;
  crops: CropRegion[];
  scale: ScaleConfig | null;
  stretch_to_mult_4: boolean;
  override_fps: [number, number] | null;
  color_matrix: ColorMatrix | null;
  color_range: ColorRange | null;
  in_frame: number | null;
  out_frame: number | null;
  audio: AudioConfig;
  naming: NamingConfig;
}

export interface AudioStreamProbe {
  stream_index: number;
  codec: string;
  sample_rate: number;
  channels: number;
  channel_layout: string;
  bit_depth: number;
}

export interface MediaProbe {
  path: string;
  width: number;
  height: number;
  fps_num: number;
  fps_den: number;
  frame_count: number;
  duration_sec: number;
  video_codec: string;
  pix_fmt: string;
  has_alpha: boolean;
  color_matrix: ColorMatrix;
  color_range: ColorRange;
  timecode: string | null;
  is_image_sequence: boolean;
  audio_streams: AudioStreamProbe[];
}

export type TaskStatus =
  | "queued"
  | "running"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled";

export interface RenderTask {
  id: string;
  sort_order: number;
  source_path: string;
  filename: string;
  status: TaskStatus;
  preset_id: string | null;
  is_custom_modified: boolean;
  probe: MediaProbe;
  settings: TaskSettings;
  progress_pct: number;
  current_step: string;
  elapsed_ms: number;
  eta_ms: number | null;
  process_fps: number;
  resolved_outputs: string[];
  error_message: string | null;
}

export interface Preset {
  id: string;
  name: string;
  is_builtin: boolean;
  ui_level_hint: UiParamLevel;
  codec: HapCodec;
  quality: QualityPreset;
  snappy: boolean;
  chunks: number;
  smart_render: boolean;
  alpha_conversion: AlphaConversion;
  audio: AudioConfig;
  naming: NamingConfig;
}

export interface ConditionalRule {
  id: string;
  priority: number;
  name: string;
  enabled: boolean;
  has_alpha: boolean | null;
  min_width: number | null;
  max_width: number | null;
  codec_in: string[];
  filename_regex: string | null;
  preset_id: string;
}

export interface AppPreferences {
  default_preset_opaque: string;
  default_preset_alpha: string;
  default_seq_fps_num: number;
  default_seq_fps_den: number;
  vfr_max_fps: number;
  compute_backend: ComputeBackend;
  desktop_notifications: boolean;
}

export interface GpuAdapterInfo {
  name: string;
  backend: string;
  device_type: string;
  vendor_id: number;
}

export interface SmartRenderCheck {
  eligible: boolean;
  mode: string;
  reasons: string[];
}

export interface PreviewFrameResponse {
  width: number;
  height: number;
  data_url: string;
  frame_index: number;
}

export const CODEC_LABELS: Record<HapCodec, string> = {
  hap: "HAP (BC1)",
  hap_alpha: "HAP Alpha (BC3)",
  hap_q: "HAP Q (YCoCg-DXT5)",
  hap_q_alpha: "HAP Q Alpha (Dual)",
  hap_alpha_only: "HAP Alpha Only (BC4)",
  hap_r: "HAP R (BC7)",
};

export const CODEC_SHORT: Record<HapCodec, string> = {
  hap: "HAP",
  hap_alpha: "HAPA",
  hap_q: "HAPQ",
  hap_q_alpha: "HAPQA",
  hap_alpha_only: "HAPAO",
  hap_r: "HAPR",
};

export function formatDurationMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms) || ms < 0) return "--:--";
  const totalSec = Math.floor(ms / 1000);
  const s = totalSec % 60;
  const m = Math.floor(totalSec / 60) % 60;
  const h = Math.floor(totalSec / 3600);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}
