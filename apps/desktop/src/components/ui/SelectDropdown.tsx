import * as SelectPrimitive from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import React from "react";

export interface SelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectDropdownProps {
  value?: string;
  onValueChange: (value: string) => void;
  options: SelectOption[];
  placeholder?: string;
  ariaLabel: string;
  disabled?: boolean;
  mixed?: boolean;
  invalid?: boolean;
  size?: "sm" | "md";
  className?: string;
}

export const SelectDropdown: React.FC<SelectDropdownProps> = ({
  value,
  onValueChange,
  options,
  placeholder = "Select...",
  ariaLabel,
  disabled = false,
  mixed = false,
  invalid = false,
  size = "sm",
  className = "",
}) => {
  const heightCls = size === "sm" ? "h-[28px] text-xs" : "h-[32px] text-sm";

  return (
    <SelectPrimitive.Root
      value={mixed ? undefined : value}
      onValueChange={onValueChange}
      disabled={disabled}
    >
      <SelectPrimitive.Trigger
        aria-label={ariaLabel}
        aria-invalid={invalid || undefined}
        className={[
          "inline-flex min-w-0 w-full items-center justify-between gap-2 overflow-hidden rounded-sm border px-2.5",
          "bg-surface-elevated text-text transition-colors duration-fast ease-studio",
          invalid ? "border-danger" : "border-border-input hover:bg-surface",
          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
          "disabled:cursor-not-allowed disabled:opacity-45",
          heightCls,
          className,
        ].join(" ")}
      >
        <span className="min-w-0 flex-1 truncate text-left">
          <SelectPrimitive.Value
            placeholder={
              <span className={mixed ? "italic text-text-muted" : "text-text-muted"}>
                {mixed ? "— Mixed —" : placeholder}
              </span>
            }
          />
        </span>
        <SelectPrimitive.Icon asChild>
          <ChevronDown className="h-3.5 w-3.5 text-text-muted shrink-0" aria-hidden="true" />
        </SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>

      <SelectPrimitive.Portal>
        <SelectPrimitive.Content
          position="popper"
          sideOffset={4}
          className="z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-md border border-border bg-surface-inset p-1 shadow-pop"
        >
          <SelectPrimitive.Viewport>
            {options.map((opt) => (
              <SelectPrimitive.Item
                key={opt.value}
                value={opt.value}
                disabled={opt.disabled}
                className={[
                  "relative flex cursor-pointer select-none items-center justify-between rounded-sm px-2.5 py-1.5 text-xs text-text outline-none",
                  "data-[highlighted]:bg-surface data-[highlighted]:text-text",
                  "data-[disabled]:pointer-events-none data-[disabled]:opacity-45",
                ].join(" ")}
              >
                <SelectPrimitive.ItemText>{opt.label}</SelectPrimitive.ItemText>
                <SelectPrimitive.ItemIndicator>
                  <Check className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                </SelectPrimitive.ItemIndicator>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
};
