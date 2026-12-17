import * as CollapsiblePrimitive from "@radix-ui/react-collapsible";
import { AlertTriangle, ChevronDown, ChevronRight } from "lucide-react";
import React from "react";
import { Button } from "./Button";

export interface CollapsibleParamGroupProps {
  title: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onToggleAll?: (open: boolean) => void;
  onReset?: () => void;
  modified?: boolean;
  hasWarning?: boolean;
  children: React.ReactNode;
}

export const CollapsibleParamGroup: React.FC<CollapsibleParamGroupProps> = ({
  title,
  open,
  onOpenChange,
  onToggleAll,
  onReset,
  modified = false,
  hasWarning = false,
  children,
}) => {
  return (
    <CollapsiblePrimitive.Root
      open={open}
      onOpenChange={onOpenChange}
      className="border-t border-[var(--td-divider)] bg-[var(--td-panel)]"
    >
      <div className="flex items-center justify-between bg-[var(--td-header)] px-3 py-1 border-b border-[var(--td-divider)]">
        <CollapsiblePrimitive.Trigger asChild>
          <button
            type="button"
            onClick={(e) => {
              if ((e.metaKey || e.ctrlKey) && onToggleAll) {
                e.preventDefault();
                onToggleAll(!open);
              }
            }}
            className="flex flex-1 items-center gap-2 text-left text-xs font-semibold text-[var(--td-text)] hover:text-[var(--td-select)] focus-visible:outline-1 focus-visible:outline-[var(--td-select)]"
          >
            {open ? (
              <ChevronDown className="h-3.5 w-3.5 text-[var(--td-label)] shrink-0" aria-hidden="true" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[var(--td-label)] shrink-0" aria-hidden="true" />
            )}
            <span>{title}</span>
            {modified && (
              <span
                className="h-1.5 w-1.5 rounded-[1px] bg-[var(--td-select)]"
                title="Modified from default"
                aria-label="Modified"
              />
            )}
            {hasWarning && (
              <AlertTriangle className="h-3.5 w-3.5 text-[var(--td-warn)] shrink-0" aria-label="Warning" />
            )}
          </button>
        </CollapsiblePrimitive.Trigger>
        {onReset && (
          <Button variant="ghost" size="sm" onClick={onReset} className="ml-2 h-[20px] px-2">
            Reset
          </Button>
        )}
      </div>

      <CollapsiblePrimitive.Content className="px-3 py-2.5 space-y-2">
        {children}
      </CollapsiblePrimitive.Content>
    </CollapsiblePrimitive.Root>
  );
};
