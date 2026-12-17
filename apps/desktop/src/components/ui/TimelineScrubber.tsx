import React from "react";
import { Button } from "./Button";

export interface TimelineScrubberProps {
  currentFrame: number;
  totalFrames: number;
  fps: number;
  inFrame: number;
  outFrame: number;
  onSeek: (frame: number) => void;
  onSetIn: (frame: number) => void;
  onSetOut: (frame: number) => void;
}

function formatTimecode(frame: number, fps: number): string {
  const safeFps = Math.max(1, Math.round(fps));
  const f = frame % safeFps;
  const totalSec = Math.floor(frame / safeFps);
  const s = totalSec % 60;
  const m = Math.floor(totalSec / 60) % 60;
  const h = Math.floor(totalSec / 3600);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}:${pad(f)}`;
}

export const TimelineScrubber: React.FC<TimelineScrubberProps> = ({
  currentFrame,
  totalFrames,
  fps,
  inFrame,
  outFrame,
  onSeek,
  onSetIn,
  onSetOut,
}) => {
  const maxFrame = Math.max(1, totalFrames - 1);
  const inPct = (inFrame / maxFrame) * 100;
  const outPct = (outFrame / maxFrame) * 100;

  return (
    <div className="space-y-1.5 rounded-md border border-border bg-surface-elevated px-3 py-2">
      <div className="relative flex items-center">
        {/* Highlighted IN..OUT active span */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute h-2 rounded-sm bg-accent/35"
          style={{ left: `${inPct}%`, width: `${Math.max(0, outPct - inPct)}%` }}
        />
        <input
          type="range"
          min={0}
          max={maxFrame}
          value={currentFrame}
          aria-label="Frame position"
          aria-valuetext={`${formatTimecode(currentFrame, fps)} (frame ${currentFrame})`}
          onChange={(e) => onSeek(Number(e.target.value))}
          className="relative z-10 h-2 w-full cursor-pointer appearance-none rounded-sm bg-surface-inset accent-accent"
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-1.5">
          <Button variant="secondary" size="sm" onClick={() => onSetIn(currentFrame)}>
            Set IN
          </Button>
          <span className="font-mono text-2xs tabular-nums text-text-muted">
            {formatTimecode(inFrame, fps)}
          </span>
        </div>

        <span className="font-mono text-xs font-semibold tabular-nums text-text">
          {formatTimecode(currentFrame, fps)}{" "}
          <span className="text-text-muted">
            ({currentFrame} / {totalFrames} f)
          </span>
        </span>

        <div className="flex items-center gap-1.5">
          <span className="font-mono text-2xs tabular-nums text-text-muted">
            {formatTimecode(outFrame, fps)}
          </span>
          <Button variant="secondary" size="sm" onClick={() => onSetOut(currentFrame)}>
            Set OUT
          </Button>
        </div>
      </div>
    </div>
  );
};
