import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Film,
  Pause,
  Volume2,
} from "lucide-react";
import React from "react";
import { ProgressBar, ProgressStatus } from "./ProgressBar";
import { SelectDropdown, SelectOption } from "./SelectDropdown";

export interface QueueTaskCardProps {
  id: string;
  filename: string;
  status: ProgressStatus;
  progressPct: number;
  videoEnabled: boolean;
  audioEnabled: boolean;
  presetValue: string;
  presetOptions: SelectOption[];
  onPresetChange: (preset: string) => void;
  targetFiles: string[];
  stepLabel: string;
  elapsedLabel: string;
  etaLabel: string;
  processFpsLabel: string;
  errorMessage?: string;
  expanded: boolean;
  selected: boolean;
  onToggleExpand: () => void;
  onSelect: (e: React.MouseEvent) => void;
  onDoubleClick?: () => void;
  onTargetClick?: (path: string) => void;
}

export const QueueTaskCard: React.FC<QueueTaskCardProps> = ({
  filename,
  status,
  progressPct,
  videoEnabled,
  audioEnabled,
  presetValue,
  presetOptions,
  onPresetChange,
  targetFiles,
  stepLabel,
  elapsedLabel,
  etaLabel,
  processFpsLabel,
  errorMessage,
  expanded,
  selected,
  onToggleExpand,
  onSelect,
  onDoubleClick,
  onTargetClick,
}) => {
  const cardSurface =
    status === "completed"
      ? "bg-[#243226] border-[#4ea854]/60 border-l-[3px] border-l-[var(--td-active)]"
      : status === "failed"
        ? "bg-[#342020] border-[var(--td-error)]/70 border-l-[3px] border-l-[var(--td-error)]"
        : status === "running"
          ? "bg-[#2b2920] border-[var(--td-select)]/70 border-l-[3px] border-l-[var(--td-select)]"
          : "bg-[#232323] border-[#4b4b4b] border-l-[3px] border-l-[var(--td-op-top)]";

  const statusIcon =
    status === "completed" ? (
      <Check className="h-4 w-4 text-[var(--td-active)] shrink-0" aria-label="Completed" />
    ) : status === "running" ? (
      <Pause className="h-4 w-4 text-[var(--td-select)] shrink-0" aria-label="Running" />
    ) : status === "failed" ? (
      <AlertCircle className="h-4 w-4 text-[var(--td-error)] shrink-0" aria-label="Failed" />
    ) : (
      <Clock className="h-4 w-4 text-[var(--td-muted)] shrink-0" aria-label={status} />
    );

  return (
    <div
      role="option"
      aria-selected={selected}
      tabIndex={0}
      onClick={onSelect}
      onDoubleClick={onDoubleClick}
      onKeyDown={(e) => {
        if (e.key === "Enter" && onDoubleClick) onDoubleClick();
      }}
      className={[
        "min-w-0 w-full overflow-hidden rounded-[3px] border shadow-card transition-colors duration-fast ease-studio select-none",
        cardSurface,
        selected
          ? "!border-[var(--td-select)] shadow-[0_0_0_1px_rgba(230,184,48,0.38),0_2px_6px_rgba(0,0,0,0.45)]"
          : "hover:border-[#626262]",
      ].join(" ")}
    >
      {/* Header row */}
      <div className="flex min-w-0 items-center gap-2 px-2.5 py-2">
        <button
          type="button"
          aria-expanded={expanded}
          aria-label={expanded ? `Collapse ${filename}` : `Expand ${filename}`}
          onClick={(e) => {
            e.stopPropagation();
            onToggleExpand();
          }}
          className="shrink-0 rounded-[2px] p-0.5 text-[var(--td-label)] hover:bg-[var(--td-hover)] hover:text-[var(--td-text)]"
        >
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          )}
        </button>

        <span
          title={filename}
          className="min-w-0 flex-1 truncate text-xs font-semibold text-[var(--td-text)]"
        >
          {filename}
        </span>

        <div className="flex shrink-0 items-center gap-1.5">
          <Film
            className={[
              "h-3.5 w-3.5",
              videoEnabled ? "text-[var(--td-op-top)]" : "text-[var(--td-muted)] opacity-35",
            ].join(" ")}
            aria-label={videoEnabled ? "Video enabled" : "Video disabled"}
          />
          <Volume2
            className={[
              "h-3.5 w-3.5",
              audioEnabled ? "text-[var(--td-op-chop)]" : "text-[var(--td-muted)] opacity-35",
            ].join(" ")}
            aria-label={audioEnabled ? "Audio enabled" : "Audio disabled"}
          />
        </div>

        <div className="w-24 sm:w-32 shrink-0">
          <ProgressBar value={progressPct} status={status} size="md" />
        </div>

        {statusIcon}
      </div>

      {/* Expanded telemetry + preset + targets */}
      {expanded && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="grid grid-cols-1 gap-3 border-t border-[var(--td-divider)] bg-[var(--td-surface-alt)] px-3 py-2.5 sm:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]"
        >
          <div className="min-w-0 space-y-2">
            <div className="flex min-w-0 items-center gap-2">
              <span className="w-12 shrink-0 text-xs text-text-muted">Preset</span>
              <div className="min-w-0 flex-1">
                <SelectDropdown
                  value={presetValue}
                  onValueChange={onPresetChange}
                  options={presetOptions}
                  ariaLabel={`Preset for ${filename}`}
                  size="sm"
                />
              </div>
            </div>

            <div className="min-w-0 space-y-1">
              <span className="block text-xs text-text-muted">Target file(s)</span>
              {targetFiles.map((path) => (
                <button
                  key={path}
                  type="button"
                  title={path}
                  onClick={() => onTargetClick?.(path)}
                  className="block w-full break-all text-left font-mono text-xs text-link hover:underline"
                >
                  {path}
                </button>
              ))}
            </div>
          </div>

          <dl className="min-w-0 grid grid-cols-[88px_minmax(0,1fr)] gap-x-2 gap-y-1 text-xs content-start">
            <dt className="text-text-muted">Step</dt>
            <dd className="min-w-0 break-words text-text">{stepLabel}</dd>
            <dt className="text-text-muted">Elapsed</dt>
            <dd className="min-w-0 font-mono tabular-nums text-text">{elapsedLabel}</dd>
            <dt className="text-text-muted">Est. remain</dt>
            <dd className="min-w-0 font-mono tabular-nums text-text">{etaLabel}</dd>
            <dt className="text-text-muted">Process fps</dt>
            <dd className="min-w-0 font-mono tabular-nums text-text">{processFpsLabel}</dd>
          </dl>

          {errorMessage && (
            <p role="alert" className="sm:col-span-2 min-w-0 break-words text-xs text-danger">
              {errorMessage}
            </p>
          )}
        </div>
      )}
    </div>
  );
};
