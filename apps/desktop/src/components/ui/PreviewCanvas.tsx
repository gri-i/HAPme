import { Camera, Grid3X3, Magnet, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import React, { useState } from "react";
import { Button } from "./Button";

export interface CropRegionOverlay {
  id: string;
  name: string;
  xPct: number;
  yPct: number;
  wPct: number;
  hPct: number;
  colorClass: string;
  selected?: boolean;
}

export interface PreviewCanvasProps {
  sourceLabel: string;
  resolutionLabel: string;
  frameDataUrl?: string | null;
  loadingFrame?: boolean;
  crops: CropRegionOverlay[];
  snapEnabled: boolean;
  snapMult4Enabled: boolean;
  onToggleSnap: () => void;
  onToggleSnapMult4: () => void;
  onSnapshot?: () => void;
  onSelectCrop?: (id: string) => void;
}

export const PreviewCanvas: React.FC<PreviewCanvasProps> = ({
  sourceLabel,
  resolutionLabel,
  frameDataUrl,
  loadingFrame = false,
  crops,
  snapEnabled,
  snapMult4Enabled,
  onToggleSnap,
  onToggleSnapMult4,
  onSnapshot,
  onSelectCrop,
}) => {
  const [bgMode, setBgMode] = useState<"black" | "checker">("checker");
  const [zoomPct, setZoomPct] = useState<number>(100);

  return (
    <div className="flex flex-col overflow-hidden rounded-md border border-border bg-bg">
      {/* Canvas viewport */}
      <div
        className={[
          "relative flex aspect-video w-full items-center justify-center overflow-hidden",
          bgMode === "checker" ? "alpha-checkerboard" : "bg-bg",
        ].join(" ")}
      >
        <div
          className="relative h-full w-full transition-transform duration-fast ease-studio"
          style={{ transform: `scale(${zoomPct / 100})` }}
        >
          {frameDataUrl ? (
            <img
              src={frameDataUrl}
              alt={`Decoded preview frame of ${sourceLabel}`}
              className="h-full w-full object-contain select-none"
              draggable={false}
            />
          ) : (
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="flex flex-col items-center gap-1 rounded-md border border-border/60 bg-surface-inset/80 px-4 py-2 text-center">
                <span className="font-mono text-xs text-text">
                  {loadingFrame ? "Decoding GPU frame..." : sourceLabel}
                </span>
                <span className="font-mono text-2xs text-text-muted">{resolutionLabel}</span>
              </div>
            </div>
          )}

          {/* Crop / Multicrop overlays */}
          {crops.map((crop) => (
            <button
              key={crop.id}
              type="button"
              onClick={() => onSelectCrop?.(crop.id)}
              aria-label={`Select crop region ${crop.name}`}
              style={{
                left: `${crop.xPct}%`,
                top: `${crop.yPct}%`,
                width: `${crop.wPct}%`,
                height: `${crop.hPct}%`,
              }}
              className={[
                "absolute border-2 transition-colors focus-visible:outline-2 focus-visible:outline-accent",
                crop.colorClass,
                crop.selected ? "bg-surface/25" : "bg-transparent hover:bg-surface/15",
              ].join(" ")}
            >
              <span className="absolute left-1 top-1 rounded-sm bg-bg/85 px-1.5 py-0.5 font-mono text-2xs text-text">
                {crop.name}
              </span>
              {crop.selected && (
                <>
                  <span className="absolute -left-1 -top-1 h-2 w-2 bg-text border border-bg" />
                  <span className="absolute -right-1 -top-1 h-2 w-2 bg-text border border-bg" />
                  <span className="absolute -bottom-1 -left-1 h-2 w-2 bg-text border border-bg" />
                  <span className="absolute -bottom-1 -right-1 h-2 w-2 bg-text border border-bg" />
                </>
              )}
            </button>
          ))}
        </div>
      </div>

      {/* Preview toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border bg-surface-elevated px-2.5 py-1.5">
        <div className="flex items-center gap-1">
          <Button
            variant="icon"
            size="sm"
            aria-label="Zoom out"
            onClick={() => setZoomPct((z) => Math.max(50, z - 25))}
          >
            <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
          <span className="w-11 text-center font-mono text-2xs tabular-nums text-text-muted">
            {zoomPct}%
          </span>
          <Button
            variant="icon"
            size="sm"
            aria-label="Zoom in"
            onClick={() => setZoomPct((z) => Math.min(400, z + 25))}
          >
            <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
          <Button
            variant="icon"
            size="sm"
            aria-label="Fit preview"
            onClick={() => setZoomPct(100)}
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
          <Button
            variant={bgMode === "checker" ? "primary" : "icon"}
            size="sm"
            aria-label="Toggle alpha checkerboard background"
            aria-pressed={bgMode === "checker"}
            onClick={() => setBgMode((b) => (b === "checker" ? "black" : "checker"))}
          >
            <Grid3X3 className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            variant={snapEnabled ? "primary" : "secondary"}
            size="sm"
            aria-pressed={snapEnabled}
            onClick={onToggleSnap}
          >
            <span className="inline-flex items-center gap-1">
              <Magnet className="h-3.5 w-3.5" aria-hidden="true" />
              Snap
            </span>
          </Button>
          <Button
            variant={snapMult4Enabled ? "primary" : "secondary"}
            size="sm"
            aria-pressed={snapMult4Enabled}
            onClick={onToggleSnapMult4}
          >
            <span className="inline-flex items-center gap-1">
              <Magnet className="h-3.5 w-3.5" aria-hidden="true" />
              ×4
            </span>
          </Button>
          {onSnapshot && (
            <Button variant="secondary" size="sm" onClick={onSnapshot}>
              <span className="inline-flex items-center gap-1">
                <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                Snapshot
              </span>
            </Button>
          )}
        </div>
      </div>
    </div>
  );
};
