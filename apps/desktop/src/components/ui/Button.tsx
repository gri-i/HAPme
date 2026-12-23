import React from "react";
import { Loader2 } from "lucide-react";

export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger" | "icon";
export type ButtonSize = "sm" | "md" | "lg";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "bg-[#48422b] text-[#f6e7b8] border border-[var(--td-select)] hover:bg-[#595134] active:opacity-90 font-semibold",
  secondary:
    "bg-[var(--td-header)] text-[var(--td-text)] border border-[var(--td-border)] hover:bg-[var(--td-hover)] active:bg-[var(--td-field)] font-medium",
  ghost:
    "bg-transparent text-[var(--td-label)] border border-transparent hover:bg-[var(--td-hover)] hover:text-[var(--td-text)] font-medium",
  danger:
    "bg-danger-surface text-[#f2b3b3] border border-[var(--td-error)] hover:bg-[var(--td-error)] hover:text-white font-semibold",
  icon:
    "bg-[var(--td-header)] text-[var(--td-text)] border border-[var(--td-border)] hover:bg-[var(--td-hover)] hover:border-[var(--td-select)]",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-[28px] px-2.5 text-xs gap-1.5 rounded-[2px]",
  md: "h-[32px] px-3 text-xs gap-1.5 rounded-[2px]",
  lg: "h-[38px] px-4 text-sm gap-2 rounded-[3px]",
};

const ICON_SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-[28px] w-[28px] p-0 rounded-[2px]",
  md: "h-[32px] w-[32px] p-0 rounded-[2px]",
  lg: "h-[38px] w-[38px] p-0 rounded-[3px]",
};

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    variant = "secondary",
    size = "md",
    loading = false,
    disabled,
    type = "button",
    className = "",
    children,
    ...rest
  },
  ref,
) {
  const isDisabled = disabled || loading;
  const sizeCls = variant === "icon" ? ICON_SIZE_CLASSES[size] : SIZE_CLASSES[size];

  return (
    <button
      ref={ref}
      type={type}
      disabled={isDisabled}
      aria-busy={loading || undefined}
      className={[
        "inline-flex flex-row flex-nowrap items-center justify-center whitespace-nowrap leading-none select-none",
        "[&>svg]:shrink-0",
        "transition-colors duration-fast ease-studio",
        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
        "disabled:opacity-45 disabled:pointer-events-none",
        VARIANT_CLASSES[variant],
        sizeCls,
        className,
      ].join(" ")}
      {...rest}
    >
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" aria-hidden="true" />}
      {children}
    </button>
  );
});
