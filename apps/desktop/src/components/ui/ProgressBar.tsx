import React from "react";

export type ProgressStatus = "queued" | "running" | "paused" | "completed" | "failed";

export interface ProgressBarProps {
  value: number;
  status?: ProgressStatus;
  size?: "sm" | "md";
  label?: string;
  className?: string;
}

const FILL_CLASSES: Record<ProgressStatus, string> = {
  queued: "bg-[#4b4b4b]",
  running: "bg-[#b89226]",
  paused: "bg-[#7d7d7d]",
  completed: "bg-[#3f9147]",
  failed: "bg-[#b83b3b]",
};

export const ProgressBar: React.FC<ProgressBarProps> = ({
  value,
  status = "running",
  size = "md",
  label,
  className = "",
}) => {
  const clamped = Math.max(0, Math.min(100, Math.round(value)));

  return (
    <div
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={clamped}
      aria-valuetext={label ?? `${clamped}% (${status})`}
      className={[
        "relative w-full overflow-hidden rounded-sm border border-border bg-surface-inset",
        size === "sm" ? "h-1.5" : "h-[18px]",
        className,
      ].join(" ")}
    >
      <div
        className={[
          "h-full transition-[width] duration-base ease-studio",
          FILL_CLASSES[status],
        ].join(" ")}
        style={{ width: `${clamped}%` }}
      />
      {size === "md" && (
        <span className="pointer-events-none absolute inset-0 flex items-center justify-center font-mono text-2xs font-semibold tabular-nums text-text drop-shadow">
          {label ?? `${clamped} %`}
        </span>
      )}
    </div>
  );
};
