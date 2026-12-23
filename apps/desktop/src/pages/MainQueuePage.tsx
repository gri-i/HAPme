import {
  Cpu,
  Download,
  FilePlus2,
  FolderPlus,
  Pause,
  Play,
  RotateCcw,
  Settings,
  Sliders,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { EditTaskModal } from "../components/EditTaskModal";
import { PreferencesModal } from "../components/PreferencesModal";
import {
  Button,
  InfoBanner,
  MenuBar,
  ProgressStatus,
  QueueTaskCard,
  SelectDropdown,
} from "../components/ui";
import { api, isTauriDesktop, listenEvent } from "../lib/ipc";
import {
  AppPreferences,
  CODEC_LABELS,
  ConditionalRule,
  formatDurationMs,
  GpuAdapterInfo,
  Preset,
  RenderTask,
  TaskSettings,
} from "../types/hapme";

export const MainQueuePage: React.FC = () => {
  const [tasks, setTasks] = useState<RenderTask[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [rules, setRules] = useState<ConditionalRule[]>([]);
  const [preferences, setPreferences] = useState<AppPreferences>({
    default_preset_opaque: "builtin-hapq-normal",
    default_preset_alpha: "builtin-hapa-normal",
    default_seq_fps_num: 30,
    default_seq_fps_den: 1,
    vfr_max_fps: 60,
    compute_backend: "auto_gpu",
    desktop_notifications: true,
  });
  const [gpuAdapters, setGpuAdapters] = useState<GpuAdapterInfo[]>([]);
  const [activeGpu, setActiveGpu] = useState<GpuAdapterInfo | null>(null);
  const [gpuReady, setGpuReady] = useState(false);

  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [isRunning, setIsRunning] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [banner, setBanner] = useState<{ variant: "info" | "warning" | "error"; text: string } | null>(
    null
  );

  // Modals & Auto-Updater
  const [editOpen, setEditOpen] = useState(false);
  const [prefsOpen, setPrefsOpen] = useState(false);
  const [appVersion, setAppVersion] = useState("0.2.3");
  const [availableUpdate, setAvailableUpdate] = useState<{
    version: string;
    notes: string | null;
  } | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updatingState, setUpdatingState] = useState<{
    stage: "downloading" | "installing";
    pct: number;
  } | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [q, p, r, prefRes] = await Promise.all([
        api.queueList(),
        api.presetList(),
        api.conditionalRulesList(),
        api.preferencesGet(),
      ]);
      setTasks(q);
      setPresets(p);
      setRules(r);
      setPreferences(prefRes.preferences);
      setGpuAdapters(prefRes.gpu_adapters);
      setActiveGpu(prefRes.active_gpu);
      setGpuReady(prefRes.gpu_ready);
      setIsRunning(q.some((t) => t.status === "running"));
    } catch (err) {
      setBanner({ variant: "error", text: String(err) });
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleCheckUpdates = useCallback(async (silent = false) => {
    if (!isTauriDesktop()) return;
    setCheckingUpdate(true);
    try {
      const res = await api.updaterCheck();
      if (res.current_version) setAppVersion(res.current_version);
      if (res.available && res.version) {
        setAvailableUpdate({ version: res.version, notes: res.notes });
      } else if (!silent) {
        setBanner({ variant: "info", text: `HAPme v${res.current_version} is up to date.` });
      }
    } catch (err) {
      if (!silent) {
        setBanner({ variant: "warning", text: `Update check failed: ${String(err)}` });
      }
    } finally {
      setCheckingUpdate(false);
    }
  }, []);

  const handleInstallUpdate = useCallback(async () => {
    setUpdatingState({ stage: "downloading", pct: 0 });
    try {
      await api.updaterInstall();
    } catch (err) {
      setUpdatingState(null);
      setBanner({ variant: "error", text: `Update failed: ${String(err)}` });
    }
  }, []);

  // Silent background update check shortly after launch
  useEffect(() => {
    if (!isTauriDesktop()) return;
    const timer = window.setTimeout(() => {
      handleCheckUpdates(true);
    }, 3000);
    return () => window.clearTimeout(timer);
  }, [handleCheckUpdates]);

  // Subscribe to live Rust GPU progress & status events + native OS drag-and-drop
  useEffect(() => {
    if (!isTauriDesktop()) return;
    const unsubs: (() => void)[] = [];

    listenEvent<{
      task_id: string;
      progress_pct: number;
      step: string;
      elapsed_ms: number;
      eta_ms: number | null;
      process_fps: number;
    }>("render:progress", (ev) => {
      setTasks((prev) =>
        prev.map((t) =>
          t.id === ev.task_id
            ? {
                ...t,
                status: "running",
                progress_pct: ev.progress_pct,
                current_step: ev.step,
                elapsed_ms: ev.elapsed_ms,
                eta_ms: ev.eta_ms,
                process_fps: ev.process_fps,
              }
            : t
        )
      );
    }).then((u) => unsubs.push(u));

    listenEvent<{ task_id: string; status: string }>("render:status", () => {
      api.queueList().then((q) => {
        setTasks(q);
        setIsRunning(q.some((t) => t.status === "running"));
      });
    }).then((u) => unsubs.push(u));

    listenEvent<{ stage: "downloading" | "installing"; pct: number }>(
      "updater:progress",
      (ev) => {
        setUpdatingState({ stage: ev.stage, pct: ev.pct ?? 0 });
      }
    ).then((u) => unsubs.push(u));

    listenEvent<{
      active_gpu: GpuAdapterInfo | null;
      gpu_adapters: GpuAdapterInfo[];
    }>("gpu:ready", (ev) => {
      setActiveGpu(ev.active_gpu);
      setGpuAdapters(ev.gpu_adapters);
      setGpuReady(true);
    }).then((u) => unsubs.push(u));

    listenEvent<boolean>("queue:idle", () => {
      setIsRunning(false);
      setIsPaused(false);
      api.queueList().then(setTasks);
    }).then((u) => unsubs.push(u));

    listenEvent<{ paths?: string[] }>("tauri://drag-drop", (payload) => {
      setDragOver(false);
      if (payload?.paths && payload.paths.length > 0) {
        importPaths(payload.paths);
      }
    }).then((u) => unsubs.push(u));

    listenEvent("tauri://drag-enter", () => setDragOver(true)).then((u) => unsubs.push(u));
    listenEvent("tauri://drag-leave", () => setDragOver(false)).then((u) => unsubs.push(u));

    return () => {
      unsubs.forEach((u) => u());
    };
  }, []);

  const importPaths = async (paths: string[]) => {
    if (paths.length === 0) return;
    try {
      const res = await api.queueImportPaths(paths);
      if (res.added.length > 0) {
        const updated = await api.queueList();
        setTasks(updated);
        setSelectedIds([res.added[0].id]);
        setExpandedIds((prev) => ({ ...prev, [res.added[0].id]: true }));
      }
      if (res.skipped.length > 0) {
        setBanner({
          variant: "warning",
          text: `Skipped ${res.skipped.length} unsupported item(s): ${res.skipped[0].reason}`,
        });
      }
    } catch (err) {
      setBanner({ variant: "error", text: `Import failed: ${err}` });
    }
  };

  const handlePickFiles = async () => {
    const paths = await api.queuePickFiles();
    await importPaths(paths);
  };

  const handlePickFolder = async () => {
    const folder = await api.queuePickFolder();
    if (folder) await importPaths([folder]);
  };

  const handleStart = async () => {
    if (!tasks.some((t) => t.status === "queued")) {
      // Re-queue selected completed/failed tasks if none are queued
      if (selectedIds.length > 0) {
        await api.queueResetTasks(selectedIds);
        setTasks(await api.queueList());
      } else {
        setBanner({ variant: "info", text: "No queued tasks to render. Add media or reset a task." });
        return;
      }
    }
    setBanner(null);
    setIsRunning(true);
    setIsPaused(false);
    await api.queueStart();
  };

  const handlePause = async () => {
    const pausedNow = await api.queuePause();
    setIsPaused(pausedNow);
  };

  const handleStop = async () => {
    await api.queueStop();
    setIsRunning(false);
    setIsPaused(false);
  };

  const handleRemoveSelected = async () => {
    if (selectedIds.length === 0) return;
    await api.queueRemove(selectedIds);
    setSelectedIds([]);
    setTasks(await api.queueList());
  };

  const handleResetSelected = async () => {
    if (selectedIds.length === 0) return;
    await api.queueResetTasks(selectedIds);
    setTasks(await api.queueList());
  };

  const handleSelectCard = (id: string, e: React.MouseEvent) => {
    if (e.ctrlKey || e.metaKey) {
      setSelectedIds((prev) =>
        prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
      );
    } else if (e.shiftKey && selectedIds.length > 0) {
      const last = tasks.findIndex((t) => t.id === selectedIds[selectedIds.length - 1]);
      const cur = tasks.findIndex((t) => t.id === id);
      if (last >= 0 && cur >= 0) {
        const [a, b] = last < cur ? [last, cur] : [cur, last];
        setSelectedIds(tasks.slice(a, b + 1).map((t) => t.id));
      }
    } else {
      setSelectedIds([id]);
    }
  };

  const handlePresetChangeOnCard = async (taskId: string, presetId: string) => {
    setSelectedIds((prev) => (prev.includes(taskId) ? prev : [taskId]));
    if (!isTauriDesktop()) {
      const preset = presets.find((p) => p.id === presetId);
      if (preset) {
        setTasks((prev) =>
          prev.map((t) =>
            t.id === taskId
              ? {
                  ...t,
                  preset_id: preset.id,
                  is_custom_modified: false,
                  settings: {
                    ...t.settings,
                    codec: preset.codec,
                    quality: preset.quality,
                    snappy: preset.snappy,
                    chunks: preset.chunks,
                    smart_render: preset.smart_render,
                    alpha_conversion: preset.alpha_conversion,
                  },
                }
              : t
          )
        );
      }
      return;
    }
    try {
      const updated = await api.taskApplyPreset(taskId, presetId);
      setTasks((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
    } catch (err) {
      setBanner({ variant: "error", text: `Failed to apply preset: ${String(err)}` });
    }
  };

  const handleSaveTaskEdits = async (
    taskIds: string[],
    presetId: string | null,
    settings: TaskSettings,
    isCustomModified: boolean
  ) => {
    const res = await api.taskUpdateBatch(taskIds, presetId, settings, isCustomModified);
    setTasks((prev) =>
      prev.map((t) => res.tasks.find((u) => u.id === t.id) ?? t)
    );
  };

  const selectedTasks = useMemo(
    () => tasks.filter((t) => selectedIds.includes(t.id)),
    [tasks, selectedIds]
  );

  const presetOptions = useMemo(
    () => presets.map((p) => ({ value: p.id, label: p.name })),
    [presets]
  );

  const mapStatus = (s: RenderTask["status"]): ProgressStatus => {
    if (s === "running") return "running";
    if (s === "completed") return "completed";
    if (s === "failed") return "failed";
    if (s === "paused") return "paused";
    return "queued";
  };

  const primarySel = selectedTasks[0];
  const isCpuMode =
    preferences.compute_backend === "cpu_fallback" || (gpuReady && !activeGpu);
  const computeLabel =
    preferences.compute_backend === "cpu_fallback"
      ? "CPU Fallback (Rayon)"
      : activeGpu
        ? `${activeGpu.name} (${activeGpu.backend})`
        : gpuReady
          ? "CPU Fallback (Rayon)"
          : "Detecting GPU...";
  const computeFooterLabel =
    preferences.compute_backend === "cpu_fallback"
      ? "CPU (Rayon)"
      : activeGpu
        ? `${activeGpu.backend} GPU`
        : gpuReady
          ? "CPU (Rayon)"
          : "GPU...";

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-bg text-text">
      {/* Top Menu Bar */}
      <MenuBar
        items={[
          { id: "add-files", label: "Add Media", onClick: handlePickFiles },
          { id: "add-folder", label: "Add Folder", onClick: handlePickFolder },
          { id: "prefs", label: "Preferences & Rules", onClick: () => setPrefsOpen(true) },
          {
            id: "updates",
            label: checkingUpdate ? "Checking Updates..." : "Check for Updates",
            onClick: () => handleCheckUpdates(false),
          },
        ]}
      />

      {availableUpdate && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--td-select)] bg-[var(--td-select-bg)] px-3 py-1.5 text-xs">
          <div className="flex items-center gap-2 text-[#f6e7b8]">
            <Download className="h-3.5 w-3.5 text-[var(--td-select)] shrink-0" />
            <span className="font-semibold">
              HAPme v{availableUpdate.version} is available
            </span>
            {updatingState && (
              <span className="font-mono text-2xs tabular-nums text-[var(--td-active)]">
                {updatingState.stage === "installing"
                  ? "Installing & restarting..."
                  : `Downloading ${Math.round(updatingState.pct)}%`}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <Button
              variant="primary"
              size="sm"
              disabled={Boolean(updatingState)}
              onClick={handleInstallUpdate}
            >
              {updatingState ? "Updating..." : "Download & Restart"}
            </Button>
            {!updatingState && (
              <Button variant="ghost" size="sm" onClick={() => setAvailableUpdate(null)}>
                Later
              </Button>
            )}
          </div>
        </div>
      )}

      {/* Action Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--td-divider)] bg-[var(--td-panel)] px-3 py-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="secondary" size="md" onClick={handlePickFiles}>
            <FilePlus2 className="h-3.5 w-3.5" />
            Add Media
          </Button>
          <Button variant="secondary" size="md" onClick={handlePickFolder}>
            <FolderPlus className="h-3.5 w-3.5" />
            Add Folder
          </Button>

          <div className="mx-1 h-5 w-px bg-border" />

          {!isRunning ? (
            <Button
              variant="primary"
              size="md"
              disabled={tasks.length === 0}
              onClick={handleStart}
            >
              <Play className="h-3.5 w-3.5" />
              Start Queue
            </Button>
          ) : (
            <>
              <Button variant="secondary" size="md" onClick={handlePause}>
                <Pause className="h-3.5 w-3.5" />
                {isPaused ? "Resume" : "Pause"}
              </Button>
              <Button variant="danger" size="md" onClick={handleStop}>
                <Square className="h-3.5 w-3.5" />
                Stop
              </Button>
            </>
          )}

          {selectedIds.length > 0 && (
            <>
              <div className="mx-1 h-5 w-px bg-border" />
              <Button variant="secondary" size="md" onClick={handleResetSelected}>
                <RotateCcw className="h-3.5 w-3.5" />
                Re-Queue
              </Button>
              <Button variant="ghost" size="md" onClick={handleRemoveSelected}>
                <Trash2 className="h-3.5 w-3.5 text-danger" />
                Remove
              </Button>
            </>
          )}
        </div>

        {/* GPU Engine Badge (TouchDesigner FPS/Cook pill style) */}
        <button
          type="button"
          onClick={() => setPrefsOpen(true)}
          title={computeLabel}
          className={[
            "inline-flex min-w-0 max-w-full items-center gap-2 rounded-[2px] border border-[var(--td-border)] bg-[var(--td-field)] px-2.5 py-1 text-2xs font-mono hover:border-[var(--td-select)]",
            isCpuMode ? "text-[var(--td-warn)]" : "text-[var(--td-active)]",
          ].join(" ")}
        >
          <Cpu
            className={[
              "h-3.5 w-3.5 shrink-0",
              isCpuMode ? "text-[var(--td-warn)]" : "text-[var(--td-op-chop)]",
            ].join(" ")}
          />
          <span className="truncate">{computeLabel}</span>
          <Settings className="h-3 w-3 shrink-0 text-[var(--td-label)]" />
        </button>
      </div>

      {banner && (
        <div className="border-b border-[var(--td-divider)] bg-[var(--td-panel)] px-3 py-2">
          <InfoBanner variant={banner.variant} onDismiss={() => setBanner(null)}>
            {banner.text}
          </InfoBanner>
        </div>
      )}

      {/* Main Split: Render Queue Network Canvas (left) + Rigidly Pinned TD Parameter Inspector (right) */}
      <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
        {/* Render Queue Pane */}
        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
          {/* TD Pane Header */}
          <div className="flex min-h-[28px] shrink-0 items-center justify-between gap-2 border-b border-[var(--td-divider)] bg-[var(--td-header)] px-2.5 py-1 select-none">
            <div className="flex min-w-0 items-center gap-2 font-mono text-2xs text-[var(--td-label)]">
              <span className="inline-block h-2 w-2 shrink-0 rounded-[1px] bg-[var(--td-op-top)]" />
              <span className="shrink-0">/hapme/</span>
              <span className="truncate font-semibold text-[var(--td-text)]">render_queue</span>
            </div>
            <span className="shrink-0 font-mono text-2xs tabular-nums text-[var(--td-muted)]">
              {tasks.length} {tasks.length === 1 ? "node" : "nodes"}
            </span>
          </div>

          <main
            className={[
              "flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto overflow-x-hidden p-3 transition-colors",
              dragOver ? "bg-[#2e2b21]" : "bg-[var(--td-canvas)]",
            ].join(" ")}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
            }}
          >
            {tasks.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center p-10 text-center">
                <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-[3px] bg-[var(--td-header)] text-[var(--td-select)]">
                  <Upload className="h-5 w-5" />
                </div>
                <h2 className="text-sm font-semibold text-[var(--td-text)]">
                  Drop videos, folders, or image sequences here
                </h2>
                <p className="mt-1 max-w-md text-xs text-[var(--td-label)]">
                  ProRes 422/4444, H.264/HEVC, AV1, PNG/JPEG/TIFF sequences, or existing HAP .mov
                  files for lossless Smart Rendering.
                </p>
                <div className="mt-4 flex items-center gap-2">
                  <Button variant="primary" size="md" onClick={handlePickFiles}>
                    <FilePlus2 className="h-3.5 w-3.5" />
                    Browse Media Files
                  </Button>
                  <Button variant="secondary" size="md" onClick={handlePickFolder}>
                    <FolderPlus className="h-3.5 w-3.5" />
                    Import Folder
                  </Button>
                </div>
              </div>
            ) : (
              <div className="space-y-2">
                {tasks.map((task) => (
                  <QueueTaskCard
                    key={task.id}
                    id={task.id}
                    filename={task.filename}
                    status={mapStatus(task.status)}
                    progressPct={task.progress_pct}
                    videoEnabled={true}
                    audioEnabled={task.settings.audio.enabled && task.probe.audio_streams.length > 0}
                    presetValue={task.preset_id ?? "builtin-hapq-normal"}
                    presetOptions={presetOptions}
                    onPresetChange={(pid) => handlePresetChangeOnCard(task.id, pid)}
                    targetFiles={task.resolved_outputs}
                    stepLabel={task.current_step}
                    elapsedLabel={formatDurationMs(task.elapsed_ms)}
                    etaLabel={formatDurationMs(task.eta_ms)}
                    processFpsLabel={
                      task.process_fps > 0 ? `${task.process_fps.toFixed(1)} fps` : "—"
                    }
                    errorMessage={task.error_message ?? undefined}
                    expanded={Boolean(expandedIds[task.id])}
                    selected={selectedIds.includes(task.id)}
                    onToggleExpand={() =>
                      setExpandedIds((prev) => ({ ...prev, [task.id]: !prev[task.id] }))
                    }
                    onSelect={(e) => handleSelectCard(task.id, e)}
                    onDoubleClick={() => {
                      setSelectedIds([task.id]);
                      setEditOpen(true);
                    }}
                  />
                ))}
              </div>
            )}
          </main>
        </div>

        {/* Right Parameter Inspector Sidebar — rigidly pinned to the right edge */}
        <aside className="flex min-h-0 w-[308px] lg:w-[330px] xl:w-[356px] shrink-0 flex-col overflow-hidden border-l border-[var(--td-divider)] bg-[var(--td-panel)]">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--td-divider)] bg-[var(--td-header)] px-3 py-2">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 shrink-0 rounded-[2px] bg-[var(--td-op-top)]" />
                <h2 className="truncate text-xs font-semibold text-[var(--td-text)]">
                  Parameter Inspector
                </h2>
              </div>
              <p className="mt-0.5 truncate font-mono text-2xs text-[var(--td-label)]">
                {selectedTasks.length === 0
                  ? "No selection"
                  : `${selectedTasks.length} task${selectedTasks.length > 1 ? "s" : ""} selected`}
              </p>
            </div>
            <Button
              variant="primary"
              size="sm"
              className="shrink-0"
              disabled={selectedTasks.length === 0}
              onClick={() => setEditOpen(true)}
            >
              <Sliders className="h-3.5 w-3.5" />
              Edit Task{selectedTasks.length > 1 ? "s" : ""}
            </Button>
          </div>

          <div className="min-w-0 flex-1 space-y-3 overflow-y-auto overflow-x-hidden p-3 text-xs">
            {!primarySel ? (
              <div className="rounded-[2px] border border-[var(--td-border)] bg-[var(--td-field)] p-4 text-center text-[var(--td-label)]">
                Select a task in the render queue to inspect source streams and target HAP
                parameters, or double-click to edit.
              </div>
            ) : (
              <>
                <section className="min-w-0 space-y-2 rounded-[2px] border border-[var(--td-border)] bg-[var(--td-surface-alt)] p-2.5">
                  <h3 className="flex items-center gap-1.5 text-2xs font-semibold uppercase tracking-wider text-[var(--td-label)]">
                    <span className="inline-block h-2 w-2 shrink-0 rounded-[1px] bg-[var(--td-op-sop)]" />
                    Source Media
                  </h3>
                  <div
                    title={primarySel.filename}
                    className="break-all rounded-[2px] border border-[var(--td-divider)] bg-[var(--td-field)] px-2 py-1 font-mono text-xs font-medium text-[var(--td-text)]"
                  >
                    {primarySel.filename}
                  </div>
                  <dl className="grid grid-cols-[102px_minmax(0,1fr)] gap-x-2 gap-y-1 text-xs">
                    <dt className="text-[var(--td-label)]">Resolution</dt>
                    <dd className="min-w-0 break-words font-mono tabular-nums text-[var(--td-text)]">
                      {primarySel.probe.width}×{primarySel.probe.height}
                    </dd>
                    <dt className="text-[var(--td-label)]">Codec / Format</dt>
                    <dd className="min-w-0 break-words font-mono text-[var(--td-text)]">
                      {primarySel.probe.video_codec} ({primarySel.probe.pix_fmt})
                    </dd>
                    <dt className="text-[var(--td-label)]">Frame Rate</dt>
                    <dd className="min-w-0 break-words font-mono tabular-nums text-[var(--td-text)]">
                      {(
                        primarySel.probe.fps_num / Math.max(1, primarySel.probe.fps_den)
                      ).toFixed(2)}{" "}
                      fps
                    </dd>
                    <dt className="text-[var(--td-label)]">Frames</dt>
                    <dd className="min-w-0 break-words font-mono tabular-nums text-[var(--td-text)]">
                      {primarySel.probe.frame_count}
                    </dd>
                    <dt className="text-[var(--td-label)]">Alpha Channel</dt>
                    <dd className="min-w-0 break-words font-mono text-[var(--td-text)]">
                      {primarySel.probe.has_alpha ? "Present" : "None"}
                    </dd>
                    <dt className="text-[var(--td-label)]">Audio Streams</dt>
                    <dd className="min-w-0 break-words font-mono text-[var(--td-op-chop)]">
                      {primarySel.probe.audio_streams.length > 0
                        ? `${primarySel.probe.audio_streams[0].channels}ch @ ${
                            primarySel.probe.audio_streams[0].sample_rate / 1000
                          }kHz`
                        : "None"}
                    </dd>
                  </dl>
                </section>

                <section className="min-w-0 space-y-2 rounded-[2px] border border-[var(--td-border)] bg-[var(--td-surface-alt)] p-2.5">
                  <h3 className="flex items-center gap-1.5 text-2xs font-semibold uppercase tracking-wider text-[var(--td-label)]">
                    <span className="inline-block h-2 w-2 shrink-0 rounded-[1px] bg-[var(--td-op-top)]" />
                    Target HAP Output
                  </h3>
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="w-14 shrink-0 text-xs text-[var(--td-label)]">Preset</span>
                    <div className="min-w-0 flex-1">
                      <SelectDropdown
                        value={primarySel.preset_id ?? undefined}
                        placeholder="Custom settings"
                        onValueChange={(pid) => handlePresetChangeOnCard(primarySel.id, pid)}
                        options={presetOptions}
                        ariaLabel={`Preset for ${primarySel.filename}`}
                        size="sm"
                      />
                    </div>
                  </div>
                  <dl className="grid grid-cols-[108px_minmax(0,1fr)] gap-x-2 gap-y-1 text-xs">
                    <dt className="text-[var(--td-label)]">Codec</dt>
                    <dd className="min-w-0 break-words font-mono font-semibold text-[var(--td-select)]">
                      {CODEC_LABELS[primarySel.settings.codec]}
                    </dd>
                    <dt className="text-[var(--td-label)]">Quality</dt>
                    <dd className="min-w-0 break-words font-mono capitalize text-[var(--td-text)]">
                      {primarySel.settings.quality}
                    </dd>
                    <dt className="text-[var(--td-label)]">Snappy / Chunks</dt>
                    <dd className="min-w-0 break-words font-mono tabular-nums text-[var(--td-text)]">
                      {primarySel.settings.snappy
                        ? `On (${primarySel.settings.chunks} chunks)`
                        : "Uncompressed"}
                    </dd>
                    <dt className="text-[var(--td-label)]">Smart Render</dt>
                    <dd className="min-w-0 break-words font-mono text-[var(--td-mode-expr)]">
                      {primarySel.settings.smart_render ? "Enabled" : "Off"}
                    </dd>
                    <dt className="text-[var(--td-label)]">Crops</dt>
                    <dd className="min-w-0 break-words font-mono tabular-nums text-[var(--td-text)]">
                      {primarySel.settings.crops.length > 0
                        ? `${primarySel.settings.crops.length} region(s)`
                        : "Full frame"}
                    </dd>
                    <dt className="text-[var(--td-label)]">Audio Export</dt>
                    <dd className="min-w-0 break-words font-mono text-[var(--td-text)]">
                      {primarySel.settings.audio.enabled
                        ? `${primarySel.settings.audio.sample_rate / 1000}kHz ${
                            primarySel.settings.audio.bit_depth.toUpperCase()
                          }`
                        : "Disabled"}
                    </dd>
                  </dl>
                </section>

                <section className="min-w-0 space-y-1.5 rounded-[2px] border border-[var(--td-border)] bg-[var(--td-surface-alt)] p-2.5">
                  <h3 className="flex items-center gap-1.5 text-2xs font-semibold uppercase tracking-wider text-[var(--td-label)]">
                    <span className="inline-block h-2 w-2 shrink-0 rounded-[1px] bg-[var(--td-op-dat)]" />
                    Output Files ({primarySel.resolved_outputs.length})
                  </h3>
                  <ul className="min-w-0 space-y-1">
                    {primarySel.resolved_outputs.map((p, i) => (
                      <li
                        key={i}
                        className="break-all rounded-[2px] border border-[var(--td-divider)] bg-[var(--td-field)] px-2 py-1 font-mono text-2xs text-[var(--td-mode-expr)]"
                        title={p}
                      >
                        {p}
                      </li>
                    ))}
                  </ul>
                </section>
              </>
            )}
          </div>
        </aside>
      </div>

      {/* Bottom TouchDesigner Timeline / Status Bar */}
      <footer className="flex min-h-[30px] shrink-0 items-center justify-between border-t border-[var(--td-divider)] bg-[var(--td-header)] px-3 py-1 font-mono text-2xs text-[var(--td-label)] select-none">
        <div className="flex items-center gap-2">
          <span className="rounded-[2px] border border-[var(--td-border)] bg-[var(--td-field)] px-2 py-0.5 tabular-nums text-[var(--td-active)]">
            {isRunning ? (isPaused ? "PAUSED" : "COOKING") : "READY"}
          </span>
          <span className="tabular-nums">
            Queue: {tasks.filter((t) => t.status === "completed").length}/{tasks.length} done
          </span>
        </div>
        <div className="flex items-center gap-2 text-[var(--td-muted)]">
          <span>HAPme v{appVersion}</span>
          <span className="text-[var(--td-border)]">|</span>
          <span>HAP · HAP Q · HAP R (BC7)</span>
          <span className="text-[var(--td-border)]">|</span>
          <span className={isCpuMode ? "text-[var(--td-warn)]" : "text-[var(--td-label)]"}>
            {computeFooterLabel}
          </span>
        </div>
      </footer>

      {/* Edit Task(s) Modal (S02-S05) */}
      <EditTaskModal
        open={editOpen}
        tasks={selectedTasks}
        presets={presets}
        onClose={() => setEditOpen(false)}
        onSave={handleSaveTaskEdits}
        onSavePreset={async (preset) => {
          await api.presetSave(preset);
          setPresets(await api.presetList());
        }}
      />

      {/* Preferences & Conditional Presets Modal (S06-S07) */}
      <PreferencesModal
        open={prefsOpen}
        preferences={preferences}
        gpuAdapters={gpuAdapters}
        activeGpu={activeGpu}
        presets={presets}
        rules={rules}
        onClose={() => setPrefsOpen(false)}
        onSavePreferences={async (p) => {
          const saved = await api.preferencesSet(p);
          setPreferences(saved);
          const refreshed = await api.preferencesGet();
          setPreferences(refreshed.preferences);
          setGpuAdapters(refreshed.gpu_adapters);
          setActiveGpu(refreshed.active_gpu);
          setGpuReady(refreshed.gpu_ready);
        }}
        onSaveRules={async (r) => {
          const saved = await api.conditionalRulesSave(r);
          setRules(saved);
        }}
      />
    </div>
  );
};
