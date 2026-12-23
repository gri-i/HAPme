import {
  AppPreferences,
  ConditionalRule,
  GpuAdapterInfo,
  Preset,
  PreviewFrameResponse,
  RenderTask,
  SmartRenderCheck,
  TaskSettings,
} from "../types/hapme";

interface TauriGlobal {
  core?: {
    invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  };
  event?: {
    listen: <T>(
      event: string,
      handler: (ev: { payload: T }) => void
    ) => Promise<() => void>;
  };
}

function getTauri(): TauriGlobal | null {
  const w = window as unknown as { __TAURI__?: TauriGlobal };
  return w.__TAURI__?.core ? w.__TAURI__ : null;
}

export function isTauriDesktop(): boolean {
  return getTauri() !== null;
}

async function invoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const t = getTauri();
  if (!t?.core) {
    throw new Error(`Tauri IPC unavailable for ${cmd}`);
  }
  return t.core.invoke<T>(cmd, args);
}

export async function listenEvent<T>(
  event: string,
  handler: (payload: T) => void
): Promise<() => void> {
  const t = getTauri();
  if (!t?.event) {
    return () => {};
  }
  return t.event.listen<T>(event, (ev) => handler(ev.payload));
}

// Built-in browser preview fallback data when opened outside the Tauri desktop binary
const FALLBACK_PRESETS: Preset[] = [
  {
    id: "builtin-hap-normal",
    name: "HAP — Fast Playback (Normal)",
    is_builtin: true,
    ui_level_hint: "basic",
    codec: "hap",
    quality: "normal",
    snappy: true,
    chunks: 8,
    smart_render: false,
    alpha_conversion: "discard",
    audio: {
      enabled: true,
      embed_in_mov: true,
      write_wav: false,
      write_multi_mono_wav: false,
      sample_rate: 48000,
      bit_depth: "pcm16",
      channels: 2,
      gain_db: 0,
      normalize_mode: null,
      normalize_target_db: -1,
      remove_silent_tracks: false,
      external_wav_path: null,
    },
    naming: {
      use_source_folder: true,
      target_folder: null,
      retain_parent_folders: 0,
      pattern: "[src_name]_[codec]",
      replace_from: "",
      replace_to: "",
      keep_versioning_at_end: false,
    },
  },
  {
    id: "builtin-hapa-normal",
    name: "HAP Alpha — Transparent Overlay",
    is_builtin: true,
    ui_level_hint: "basic",
    codec: "hap_alpha",
    quality: "normal",
    snappy: true,
    chunks: 8,
    smart_render: false,
    alpha_conversion: "preserve",
    audio: {
      enabled: true,
      embed_in_mov: true,
      write_wav: false,
      write_multi_mono_wav: false,
      sample_rate: 48000,
      bit_depth: "pcm16",
      channels: 2,
      gain_db: 0,
      normalize_mode: null,
      normalize_target_db: -1,
      remove_silent_tracks: false,
      external_wav_path: null,
    },
    naming: {
      use_source_folder: true,
      target_folder: null,
      retain_parent_folders: 0,
      pattern: "[src_name]_[codec]",
      replace_from: "",
      replace_to: "",
      keep_versioning_at_end: false,
    },
  },
  {
    id: "builtin-hapq-normal",
    name: "HAP Q — High Quality Show Master",
    is_builtin: true,
    ui_level_hint: "basic",
    codec: "hap_q",
    quality: "normal",
    snappy: true,
    chunks: 12,
    smart_render: false,
    alpha_conversion: "discard",
    audio: {
      enabled: true,
      embed_in_mov: true,
      write_wav: false,
      write_multi_mono_wav: false,
      sample_rate: 48000,
      bit_depth: "pcm16",
      channels: 2,
      gain_db: 0,
      normalize_mode: null,
      normalize_target_db: -1,
      remove_silent_tracks: false,
      external_wav_path: null,
    },
    naming: {
      use_source_folder: true,
      target_folder: null,
      retain_parent_folders: 0,
      pattern: "[src_name]_[codec]",
      replace_from: "",
      replace_to: "",
      keep_versioning_at_end: false,
    },
  },
  {
    id: "builtin-hapr-normal",
    name: "HAP R (BC7) — Reference Mastering",
    is_builtin: true,
    ui_level_hint: "advanced",
    codec: "hap_r",
    quality: "normal",
    snappy: true,
    chunks: 16,
    smart_render: false,
    alpha_conversion: "preserve",
    audio: {
      enabled: true,
      embed_in_mov: true,
      write_wav: false,
      write_multi_mono_wav: false,
      sample_rate: 48000,
      bit_depth: "pcm16",
      channels: 2,
      gain_db: 0,
      normalize_mode: null,
      normalize_target_db: -1,
      remove_silent_tracks: false,
      external_wav_path: null,
    },
    naming: {
      use_source_folder: true,
      target_folder: null,
      retain_parent_folders: 0,
      pattern: "[src_name]_[codec]",
      replace_from: "",
      replace_to: "",
      keep_versioning_at_end: false,
    },
  },
];

export const api = {
  async queueList(): Promise<RenderTask[]> {
    if (!isTauriDesktop()) return [];
    return invoke<RenderTask[]>("queue_list");
  },
  async queueImportPaths(
    paths: string[]
  ): Promise<{ added: RenderTask[]; skipped: { path: string; reason: string }[] }> {
    if (!isTauriDesktop()) return { added: [], skipped: [] };
    return invoke("queue_import_paths", { paths });
  },
  async queuePickFiles(): Promise<string[]> {
    if (!isTauriDesktop()) return [];
    return invoke<string[]>("queue_pick_files");
  },
  async queuePickFolder(): Promise<string | null> {
    if (!isTauriDesktop()) return null;
    return invoke<string | null>("queue_pick_folder");
  },
  async queueRemove(taskIds: string[]): Promise<number> {
    if (!isTauriDesktop()) return 0;
    return invoke<number>("queue_remove", { taskIds });
  },
  async queueResetTasks(taskIds: string[]): Promise<void> {
    if (!isTauriDesktop()) return;
    return invoke<void>("queue_reset_tasks", { taskIds });
  },
  async queueStart(): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("queue_start");
  },
  async queuePause(): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("queue_pause");
  },
  async queueStop(): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("queue_stop");
  },
  async taskApplyPreset(taskId: string, presetId: string): Promise<RenderTask> {
    return invoke<RenderTask>("task_apply_preset", { taskId, presetId });
  },
  async taskUpdateBatch(
    taskIds: string[],
    presetId: string | null,
    settings: TaskSettings,
    isCustomModified: boolean
  ): Promise<{ tasks: RenderTask[]; smart_render: SmartRenderCheck | null }> {
    return invoke("task_update_batch", {
      req: {
        task_ids: taskIds,
        preset_id: presetId,
        settings,
        is_custom_modified: isCustomModified,
      },
    });
  },
  async previewDecodeFrame(
    taskId: string,
    frameIndex: number,
    maxDim = 960
  ): Promise<PreviewFrameResponse> {
    return invoke<PreviewFrameResponse>("preview_decode_frame", {
      taskId,
      frameIndex,
      maxDim,
    });
  },
  async previewSnapshot(taskId: string, frameIndex: number): Promise<string | null> {
    return invoke<string | null>("preview_snapshot", { taskId, frameIndex });
  },
  async cropAutoDetect(
    taskId: string,
    snapMult4: boolean
  ): Promise<{ x: number; y: number; width: number; height: number }> {
    return invoke("crop_auto_detect", { taskId, snapMult4 });
  },
  async presetList(): Promise<Preset[]> {
    if (!isTauriDesktop()) return FALLBACK_PRESETS;
    return invoke<Preset[]>("preset_list");
  },
  async presetSave(preset: Preset): Promise<Preset> {
    return invoke<Preset>("preset_save", { preset });
  },
  async presetDelete(id: string): Promise<boolean> {
    return invoke<boolean>("preset_delete", { id });
  },
  async conditionalRulesList(): Promise<ConditionalRule[]> {
    if (!isTauriDesktop()) return [];
    return invoke<ConditionalRule[]>("conditional_rules_list");
  },
  async conditionalRulesSave(rules: ConditionalRule[]): Promise<ConditionalRule[]> {
    return invoke<ConditionalRule[]>("conditional_rules_save", { rules });
  },
  async preferencesGet(): Promise<{
    preferences: AppPreferences;
    gpu_adapters: GpuAdapterInfo[];
    active_gpu: GpuAdapterInfo | null;
    gpu_ready: boolean;
  }> {
    if (!isTauriDesktop()) {
      return {
        preferences: {
          default_preset_opaque: "builtin-hapq-normal",
          default_preset_alpha: "builtin-hapa-normal",
          default_seq_fps_num: 30,
          default_seq_fps_den: 1,
          vfr_max_fps: 60,
          compute_backend: "auto_gpu",
          desktop_notifications: true,
        },
        gpu_adapters: [
          {
            name: "NVIDIA GeForce RTX 4080 Laptop GPU",
            backend: "Vulkan",
            device_type: "DiscreteGpu",
            vendor_id: 4318,
          },
        ],
        active_gpu: {
          name: "NVIDIA GeForce RTX 4080 Laptop GPU",
          backend: "Vulkan",
          device_type: "DiscreteGpu",
          vendor_id: 4318,
        },
        gpu_ready: true,
      };
    }
    return invoke("preferences_get");
  },
  async preferencesSet(preferences: AppPreferences): Promise<AppPreferences> {
    return invoke<AppPreferences>("preferences_set", { preferences });
  },
  async updaterCheck(): Promise<{
    available: boolean;
    current_version: string;
    version: string | null;
    notes: string | null;
    date: string | null;
  }> {
    if (!isTauriDesktop()) {
      return {
        available: false,
        current_version: "0.2.3",
        version: null,
        notes: null,
        date: null,
      };
    }
    return invoke("updater_check");
  },
  async updaterInstall(): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("updater_install");
  },
};
