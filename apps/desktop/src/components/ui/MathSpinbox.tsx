import { ChevronDown, ChevronUp } from "lucide-react";
import React, { useEffect, useId, useState } from "react";
import { evaluateMathExpression } from "../../lib/mathEval";

export interface MathSpinboxProps {
  value: number;
  onChange: (next: number) => void;
  min?: number;
  max?: number;
  step?: number;
  integer?: boolean;
  suffix?: string;
  ariaLabel: string;
  disabled?: boolean;
  mixed?: boolean;
  size?: "sm" | "md";
  className?: string;
}

export const MathSpinbox: React.FC<MathSpinboxProps> = ({
  value,
  onChange,
  min = Number.NEGATIVE_INFINITY,
  max = Number.POSITIVE_INFINITY,
  step = 1,
  integer = true,
  suffix,
  ariaLabel,
  disabled = false,
  mixed = false,
  size = "sm",
  className = "",
}) => {
  const errId = useId();
  const [draft, setDraft] = useState<string>(mixed ? "" : String(value));
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraft(mixed ? "" : String(value));
    setError(null);
  }, [value, mixed]);

  const clampAndRound = (n: number): number => {
    const rounded = integer ? Math.round(n) : Math.round(n * 1000) / 1000;
    return Math.min(max, Math.max(min, rounded));
  };

  const commit = (raw: string) => {
    if (raw.trim() === "" && mixed) {
      setError(null);
      return;
    }
    const evaluated = evaluateMathExpression(raw);
    if (evaluated === null) {
      setError("Invalid expression");
      return;
    }
    const clamped = clampAndRound(evaluated);
    setError(null);
    setDraft(String(clamped));
    onChange(clamped);
  };

  const nudge = (delta: number) => {
    if (disabled) return;
    const base = Number.isFinite(value) ? value : 0;
    const next = clampAndRound(base + delta);
    setError(null);
    setDraft(String(next));
    onChange(next);
  };

  const heightCls = size === "sm" ? "h-[26px]" : "h-[30px]";

  return (
    <div className={["flex flex-col gap-1", className].join(" ")}>
      <div
        className={[
          "flex items-stretch overflow-hidden rounded-sm border bg-surface-inset transition-colors duration-fast",
          error ? "border-danger" : "border-border-input focus-within:border-accent",
          disabled ? "opacity-45" : "",
          heightCls,
        ].join(" ")}
      >
        <input
          type="text"
          role="spinbutton"
          aria-label={ariaLabel}
          aria-valuenow={mixed ? undefined : value}
          aria-valuemin={Number.isFinite(min) ? min : undefined}
          aria-valuemax={Number.isFinite(max) ? max : undefined}
          aria-invalid={Boolean(error) || undefined}
          aria-describedby={error ? errId : undefined}
          disabled={disabled}
          value={draft}
          placeholder={mixed ? "— Mixed —" : undefined}
          onChange={(e) => {
            setDraft(e.target.value);
            if (error) setError(null);
          }}
          onBlur={() => commit(draft)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              commit(draft);
            } else if (e.key === "Escape") {
              setDraft(mixed ? "" : String(value));
              setError(null);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              const mult = e.shiftKey ? 10 : e.altKey ? 4 : 1;
              nudge(step * mult);
            } else if (e.key === "ArrowDown") {
              e.preventDefault();
              const mult = e.shiftKey ? 10 : e.altKey ? 4 : 1;
              nudge(-step * mult);
            }
          }}
          className="w-full min-w-0 bg-transparent px-2 text-center font-mono text-xs tabular-nums text-text placeholder:italic placeholder:text-text-muted focus:outline-none"
        />
        {suffix && (
          <span className="flex items-center pr-1.5 font-mono text-2xs text-text-muted select-none">
            {suffix}
          </span>
        )}
        <div className="flex flex-col border-l border-border">
          <button
            type="button"
            tabIndex={-1}
            disabled={disabled}
            aria-label={`Increase ${ariaLabel}`}
            onClick={() => nudge(step)}
            className="flex flex-1 items-center justify-center px-1 text-text-muted hover:bg-surface-elevated hover:text-text"
          >
            <ChevronUp className="h-2.5 w-2.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            tabIndex={-1}
            disabled={disabled}
            aria-label={`Decrease ${ariaLabel}`}
            onClick={() => nudge(-step)}
            className="flex flex-1 items-center justify-center border-t border-border px-1 text-text-muted hover:bg-surface-elevated hover:text-text"
          >
            <ChevronDown className="h-2.5 w-2.5" aria-hidden="true" />
          </button>
        </div>
      </div>
      {error && (
        <span id={errId} role="alert" className="text-2xs text-danger">
          {error}
        </span>
      )}
    </div>
  );
};
