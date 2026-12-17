import * as SwitchPrimitive from "@radix-ui/react-switch";
import React, { useId } from "react";

export interface ToggleSwitchProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label?: string;
  description?: string;
  disabled?: boolean;
  size?: "sm" | "md";
  id?: string;
  className?: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  checked,
  onCheckedChange,
  label,
  description,
  disabled = false,
  size = "sm",
  id,
  className = "",
}) => {
  const autoId = useId();
  const switchId = id ?? autoId;

  const trackSize = size === "sm" ? "h-[18px] w-[32px]" : "h-[20px] w-[36px]";
  const thumbSize =
    size === "sm"
      ? "h-[12px] w-[12px] translate-x-[2px] data-[state=checked]:translate-x-[16px]"
      : "h-[14px] w-[14px] translate-x-[2px] data-[state=checked]:translate-x-[18px]";

  return (
    <div className={["inline-flex items-center gap-2.5", className].join(" ")}>
      <SwitchPrimitive.Root
        id={switchId}
        checked={checked}
        onCheckedChange={onCheckedChange}
        disabled={disabled}
        className={[
          "relative inline-flex shrink-0 cursor-pointer items-center rounded-[2px] border",
          "transition-colors duration-fast ease-studio",
          "bg-[var(--td-field)] border-[var(--td-border)]",
          "data-[state=checked]:bg-[#2f4e32] data-[state=checked]:border-[var(--td-active)]",
          "focus-visible:outline-1 focus-visible:outline-[var(--td-select)]",
          "disabled:cursor-not-allowed disabled:opacity-45",
          trackSize,
        ].join(" ")}
      >
        <SwitchPrimitive.Thumb
          className={[
            "pointer-events-none block rounded-[1px] transition-transform duration-fast ease-studio",
            "bg-[var(--td-muted)] data-[state=checked]:bg-[#dff7e1]",
            thumbSize,
          ].join(" ")}
        />
      </SwitchPrimitive.Root>
      {label && (
        <label
          htmlFor={switchId}
          className={[
            "select-none text-sm leading-tight",
            disabled ? "text-text-disabled cursor-not-allowed" : "text-text cursor-pointer",
          ].join(" ")}
        >
          <span className="block">{label}</span>
          {description && <span className="block text-xs text-text-muted">{description}</span>}
        </label>
      )}
    </div>
  );
};
