import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import { Cpu, Plus, X } from "lucide-react";
import React, { useEffect, useState } from "react";
import {
  AppPreferences,
  ComputeBackend,
  ConditionalRule,
  GpuAdapterInfo,
  Preset,
} from "../types/hapme";
import {
  Button,
  ConditionalRuleModel,
  InfoBanner,
  MathSpinbox,
  RuleBuilderRow,
  SelectDropdown,
  ToggleSwitch,
} from "./ui";

export interface PreferencesModalProps {
  open: boolean;
  preferences: AppPreferences;
  gpuAdapters: GpuAdapterInfo[];
  activeGpu: GpuAdapterInfo | null;
  presets: Preset[];
  rules: ConditionalRule[];
  onClose: () => void;
  onSavePreferences: (prefs: AppPreferences) => Promise<void>;
  onSaveRules: (rules: ConditionalRule[]) => Promise<void>;
}

function toUiRule(r: ConditionalRule): ConditionalRuleModel {
  if (r.has_alpha !== null) {
    return {
      id: r.id,
      enabled: r.enabled,
      field: "has_alpha",
      operator: "is",
      value: r.has_alpha ? "true" : "false",
      presetId: r.preset_id,
    };
  }
  if (r.min_width !== null) {
    return {
      id: r.id,
      enabled: r.enabled,
      field: "width",
      operator: ">=",
      value: String(r.min_width),
      presetId: r.preset_id,
    };
  }
  if (r.codec_in.length > 0) {
    return {
      id: r.id,
      enabled: r.enabled,
      field: "codec",
      operator: "is",
      value: r.codec_in[0],
      presetId: r.preset_id,
    };
  }
  return {
    id: r.id,
    enabled: r.enabled,
    field: "filename",
    operator: "matches",
    value: r.filename_regex ?? "",
    presetId: r.preset_id,
  };
}

function fromUiRule(r: ConditionalRuleModel, idx: number): ConditionalRule {
  return {
    id: r.id,
    priority: idx,
    name: `Rule ${idx + 1}`,
    enabled: r.enabled,
    has_alpha: r.field === "has_alpha" ? r.value.toLowerCase() === "true" : null,
    min_width: r.field === "width" ? Number(r.value) || 3840 : null,
    max_width: null,
    codec_in: r.field === "codec" && r.value ? [r.value] : [],
    filename_regex: r.field === "filename" && r.value ? r.value : null,
    preset_id: r.presetId,
  };
}

export const PreferencesModal: React.FC<PreferencesModalProps> = ({
  open,
  preferences,
  gpuAdapters,
  activeGpu,
  presets,
  rules,
  onClose,
  onSavePreferences,
  onSaveRules,
}) => {
  const [draft, setDraft] = useState<AppPreferences>(preferences);
  const [uiRules, setUiRules] = useState<ConditionalRuleModel[]>(rules.map(toUiRule));
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (open) {
      setDraft(preferences);
      setUiRules(rules.map(toUiRule));
    }
  }, [open, preferences, rules]);

  const presetOptions = presets.map((p) => ({ value: p.id, label: p.name }));

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSavePreferences(draft);
      await onSaveRules(uiRules.map(fromUiRule));
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const addRule = () => {
    setUiRules((prev) => [
      ...prev,
      {
        id: `rule-${Date.now()}`,
        enabled: true,
        field: "has_alpha",
        operator: "is",
        value: "true",
        presetId: presets[0]?.id ?? "builtin-hapa-normal",
      },
    ]);
  };

  return (
    <Dialog.Root open={open} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg/80 backdrop-blur-xs" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 flex max-h-[85vh] w-[92vw] max-w-[760px] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-lg border border-border bg-surface shadow-modal">
          <div className="flex items-center justify-between border-b border-border bg-surface-elevated px-4 py-2.5">
            <Dialog.Title className="text-sm font-semibold text-text">
              Preferences & Conditional Presets
            </Dialog.Title>
            <Button variant="ghost" size="sm" aria-label="Close preferences" onClick={onClose}>
              <X className="h-4 w-4" />
            </Button>
          </div>

          <Tabs.Root defaultValue="general" className="flex min-h-0 flex-1 flex-col">
            <Tabs.List className="flex flex-wrap gap-0.5 border-b border-[var(--td-divider)] bg-[var(--td-surface-alt)] px-3 pt-1.5">
              <Tabs.Trigger
                value="general"
                className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
              >
                Performance & Defaults
              </Tabs.Trigger>
              <Tabs.Trigger
                value="rules"
                className="rounded-t-[3px] border border-b-0 border-[#262626] bg-[#353535] px-3 py-1 text-xs font-medium text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] data-[state=active]:border-t-2 data-[state=active]:border-t-[var(--td-select)] data-[state=active]:bg-[var(--td-panel)] data-[state=active]:font-semibold data-[state=active]:text-[var(--td-text)]"
              >
                Conditional Presets ({uiRules.length})
              </Tabs.Trigger>
            </Tabs.List>

            <Tabs.Content value="general" className="space-y-4 overflow-y-auto p-4 text-xs">
              <div className="space-y-2 rounded-sm border border-border bg-surface-elevated p-3">
                <div className="flex items-center gap-2 font-semibold text-text">
                  <Cpu className="h-4 w-4 text-accent" />
                  <span>GPU Acceleration Engine</span>
                </div>
                {draft.compute_backend === "cpu_fallback" ? (
                  <InfoBanner variant="warning">
                    <strong>CPU Fallback (Rayon Multi-core)</strong> — GPU compute is bypassed;
                    encoding will run on CPU threads.
                  </InfoBanner>
                ) : activeGpu ? (
                  <InfoBanner variant="success">
                    <strong>Active GPU: {activeGpu.name}</strong> — Backend: {activeGpu.backend} ({activeGpu.device_type}), triple-buffered async compute + Rayon parallel Snappy.
                  </InfoBanner>
                ) : (
                  <InfoBanner variant="warning">
                    <strong>No Vulkan/Metal GPU detected</strong> — Encoding will run on the multi-threaded CPU fallback engine.
                  </InfoBanner>
                )}

                <div className="grid grid-cols-[160px_1fr] items-center gap-y-2.5 pt-1">
                  <span className="text-text-muted">Compute Backend</span>
                  <SelectDropdown
                    ariaLabel="Compute backend"
                    value={draft.compute_backend}
                    onValueChange={(v) =>
                      setDraft({ ...draft, compute_backend: v as ComputeBackend })
                    }
                    options={[
                      { value: "auto_gpu", label: "Auto GPU (Vulkan / Metal — Fastest)" },
                      { value: "cpu_fallback", label: "CPU Fallback (Rayon Multi-core)" },
                    ]}
                  />

                  <span className="text-text-muted">Detected Adapters</span>
                  <div className="space-y-1 font-mono text-2xs text-text-muted">
                    {gpuAdapters.map((a, i) => (
                      <div key={i}>
                        {a.name} — {a.backend} ({a.device_type})
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-[180px_1fr] items-center gap-y-3 rounded-sm border border-border bg-surface-elevated p-3">
                <span className="text-text-muted">Default Preset (Opaque)</span>
                <SelectDropdown
                  ariaLabel="Default preset for opaque video"
                  value={draft.default_preset_opaque}
                  onValueChange={(v) => setDraft({ ...draft, default_preset_opaque: v })}
                  options={presetOptions}
                />

                <span className="text-text-muted">Default Preset (With Alpha)</span>
                <SelectDropdown
                  ariaLabel="Default preset for video with alpha"
                  value={draft.default_preset_alpha}
                  onValueChange={(v) => setDraft({ ...draft, default_preset_alpha: v })}
                  options={presetOptions}
                />

                <span className="text-text-muted">Image Sequence Default FPS</span>
                <MathSpinbox
                  ariaLabel="Default image sequence FPS"
                  value={draft.default_seq_fps_num}
                  min={1}
                  max={240}
                  onChange={(v) =>
                    setDraft({ ...draft, default_seq_fps_num: v, default_seq_fps_den: 1 })
                  }
                />

                <span className="text-text-muted">VFR Max FPS Cap</span>
                <MathSpinbox
                  ariaLabel="VFR max FPS cap"
                  value={draft.vfr_max_fps}
                  min={24}
                  max={240}
                  onChange={(v) => setDraft({ ...draft, vfr_max_fps: v })}
                />

                <span className="text-text-muted">Notifications</span>
                <ToggleSwitch
                  checked={draft.desktop_notifications}
                  onCheckedChange={(v) => setDraft({ ...draft, desktop_notifications: v })}
                  label="Show desktop notification when render queue finishes"
                />
              </div>
            </Tabs.Content>

            <Tabs.Content value="rules" className="space-y-3 overflow-y-auto p-4 text-xs">
              <div className="flex items-center justify-between">
                <p className="text-text-muted">
                  Rules are evaluated top-to-bottom on import; the first matching rule selects the
                  preset automatically.
                </p>
                <Button variant="secondary" size="sm" onClick={addRule}>
                  <Plus className="h-3.5 w-3.5" />
                  Add Rule
                </Button>
              </div>

              {uiRules.length === 0 ? (
                <div className="rounded-sm border border-dashed border-border bg-surface-inset p-6 text-center text-text-muted">
                  No conditional rules configured yet. Default presets by alpha channel will be used
                  on import.
                </div>
              ) : (
                <div className="space-y-2">
                  {uiRules.map((rule, idx) => (
                    <RuleBuilderRow
                      key={rule.id}
                      rule={rule}
                      presetOptions={presetOptions}
                      canMoveUp={idx > 0}
                      canMoveDown={idx < uiRules.length - 1}
                      onChange={(next) =>
                        setUiRules((prev) => prev.map((r, i) => (i === idx ? next : r)))
                      }
                      onMoveUp={() => {
                        if (idx === 0) return;
                        setUiRules((prev) => {
                          const copy = [...prev];
                          [copy[idx - 1], copy[idx]] = [copy[idx], copy[idx - 1]];
                          return copy;
                        });
                      }}
                      onMoveDown={() => {
                        if (idx >= uiRules.length - 1) return;
                        setUiRules((prev) => {
                          const copy = [...prev];
                          [copy[idx + 1], copy[idx]] = [copy[idx], copy[idx + 1]];
                          return copy;
                        });
                      }}
                      onDelete={() =>
                        setUiRules((prev) => prev.filter((_, i) => i !== idx))
                      }
                    />
                  ))}
                </div>
              )}
            </Tabs.Content>
          </Tabs.Root>

          <div className="flex items-center justify-end gap-2 border-t border-border bg-surface-elevated px-4 py-2.5">
            <Button variant="secondary" size="md" onClick={onClose}>
              Cancel
            </Button>
            <Button variant="primary" size="md" loading={saving} onClick={handleSave}>
              Save Settings
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
};
