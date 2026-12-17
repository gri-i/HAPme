import React, { useRef } from "react";
import { InfoBanner } from "./InfoBanner";

export interface NamingToken {
  label: string;
  token: string;
}

export interface NamingTokenEditorProps {
  pattern: string;
  onPatternChange: (pattern: string) => void;
  tokens: NamingToken[];
  previewOutputs: string[];
  ariaLabel?: string;
}

export const NamingTokenEditor: React.FC<NamingTokenEditorProps> = ({
  pattern,
  onPatternChange,
  tokens,
  previewOutputs,
  ariaLabel = "Output filename pattern",
}) => {
  const inputRef = useRef<HTMLInputElement>(null);

  const uniqueCount = new Set(previewOutputs).size;
  const hasCollision = previewOutputs.length > 1 && uniqueCount < previewOutputs.length;

  const insertToken = (tok: string) => {
    const el = inputRef.current;
    if (!el) {
      onPatternChange(pattern + tok);
      return;
    }
    const start = el.selectionStart ?? pattern.length;
    const end = el.selectionEnd ?? pattern.length;
    const next = pattern.slice(0, start) + tok + pattern.slice(end);
    onPatternChange(next);
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(start + tok.length, start + tok.length);
    });
  };

  return (
    <div className="space-y-2">
      <input
        ref={inputRef}
        type="text"
        aria-label={ariaLabel}
        aria-invalid={hasCollision || undefined}
        value={pattern}
        onChange={(e) => onPatternChange(e.target.value)}
        className={[
          "h-[30px] w-full rounded-sm border bg-surface-inset px-2.5 font-mono text-xs text-text",
          "focus:outline-none focus:border-accent",
          hasCollision ? "border-danger" : "border-border-input",
        ].join(" ")}
      />

      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Insert naming tokens">
        {tokens.map((t) => (
          <button
            key={t.token}
            type="button"
            onClick={() => insertToken(t.token)}
            className="rounded-sm border border-border bg-surface-elevated px-2 py-1 text-2xs font-medium text-text hover:border-border-input hover:bg-surface"
          >
            {t.label}
          </button>
        ))}
      </div>

      {hasCollision && (
        <InfoBanner variant="error" compact>
          Filename collision detected across outputs. Add <code>[crop_name]</code> or{" "}
          <code>[crop_index]</code>.
        </InfoBanner>
      )}

      <div
        aria-live="polite"
        className="space-y-0.5 rounded-sm border border-border bg-surface-inset px-2.5 py-2"
      >
        {previewOutputs.map((out, i) => (
          <div
            key={`${out}-${i}`}
            className={[
              "truncate font-mono text-xs",
              hasCollision ? "text-danger" : "text-link",
            ].join(" ")}
          >
            {out}
          </div>
        ))}
      </div>
    </div>
  );
};
