import { Plus } from "lucide-react";
import React from "react";
import { Button } from "./Button";
import { SelectDropdown } from "./SelectDropdown";

export type AudioLayout = "mono" | "stereo" | "dual_stereo" | "5.1" | "7.1";

const LAYOUT_SLOTS: Record<AudioLayout, string[]> = {
  mono: ["M"],
  stereo: ["L", "R"],
  dual_stereo: ["L1", "R1", "L2", "R2"],
  "5.1": ["L", "R", "C", "LFE", "Ls", "Rs"],
  "7.1": ["L", "R", "C", "LFE", "Ls", "Rs", "Lb", "Rb"],
};

export interface AudioSourceChannel {
  id: string;
  fileLabel: string;
  trackLabel: string;
  channelLabel: string;
  silent?: boolean;
}

export interface AudioRoutingMatrixProps {
  layout: AudioLayout;
  onLayoutChange: (layout: AudioLayout) => void;
  channels: AudioSourceChannel[];
  /** Map of targetSlot -> sourceChannelId */
  routing: Record<string, string>;
  onRoute: (targetSlot: string, sourceChannelId: string) => void;
  onAttachExternalWav?: () => void;
}

export const AudioRoutingMatrix: React.FC<AudioRoutingMatrixProps> = ({
  layout,
  onLayoutChange,
  channels,
  routing,
  onRoute,
  onAttachExternalWav,
}) => {
  const slots = LAYOUT_SLOTS[layout];

  return (
    <div className="space-y-2.5">
      <div className="flex items-center gap-2">
        <span className="w-16 shrink-0 text-xs text-text-muted">Layout</span>
        <SelectDropdown
          ariaLabel="Audio output layout"
          value={layout}
          onValueChange={(v) => onLayoutChange(v as AudioLayout)}
          options={[
            { value: "mono", label: "Mono" },
            { value: "stereo", label: "Stereo" },
            { value: "dual_stereo", label: "Dual Stereo" },
            { value: "5.1", label: "5.1 Surround" },
            { value: "7.1", label: "7.1 Surround" },
          ]}
        />
        {onAttachExternalWav && (
          <Button variant="secondary" size="sm" onClick={onAttachExternalWav}>
            <span className="inline-flex items-center gap-1">
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              WAV
            </span>
          </Button>
        )}
      </div>

      {channels.length === 0 ? (
        <div className="rounded-sm border border-border bg-surface-inset p-4 text-center text-xs text-text-muted">
          No embedded audio tracks detected. Attach an external WAV file to add audio.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-sm border border-border bg-surface-inset">
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="border-b border-border bg-surface-elevated text-text-muted">
                <th scope="col" className="px-2.5 py-1.5 text-left font-medium">
                  Source
                </th>
                <th scope="col" className="px-2 py-1.5 text-left font-medium">
                  Track / Ch
                </th>
                {slots.map((slot) => (
                  <th
                    key={slot}
                    scope="col"
                    className="w-9 px-1.5 py-1.5 text-center font-mono text-2xs font-semibold"
                  >
                    {slot}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {channels.map((ch) => (
                <tr key={ch.id} className="border-t border-border/50">
                  <th scope="row" className="px-2.5 py-1.5 text-left font-mono font-normal text-link">
                    {ch.fileLabel}
                  </th>
                  <td className="px-2 py-1.5 font-mono text-2xs text-text-muted">
                    {ch.trackLabel} · {ch.channelLabel}
                    {ch.silent && (
                      <span className="ml-1.5 rounded-sm bg-warning-surface px-1 py-0.5 text-warning">
                        Silent
                      </span>
                    )}
                  </td>
                  {slots.map((slot) => {
                    const active = routing[slot] === ch.id;
                    return (
                      <td key={slot} className="px-1.5 py-1.5 text-center">
                        <button
                          type="button"
                          role="radio"
                          aria-checked={active}
                          aria-label={`Route ${ch.fileLabel} ${ch.trackLabel} ${ch.channelLabel} to ${slot}`}
                          onClick={() => onRoute(slot, ch.id)}
                          className={[
                            "inline-flex h-4 w-4 items-center justify-center rounded-pill border transition-colors",
                            active
                              ? "border-accent bg-accent"
                              : "border-border-input bg-bg hover:border-text",
                          ].join(" ")}
                        >
                          {active && <span className="h-1.5 w-1.5 rounded-pill bg-on-accent" />}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
