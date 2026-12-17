import { ArrowDown, ArrowUp, GripVertical, Trash2 } from "lucide-react";
import React from "react";
import { Button } from "./Button";
import { SelectDropdown, SelectOption } from "./SelectDropdown";
import { ToggleSwitch } from "./ToggleSwitch";

export interface ConditionalRuleModel {
  id: string;
  enabled: boolean;
  field: string;
  operator: string;
  value: string;
  presetId: string;
}

export interface RuleBuilderRowProps {
  rule: ConditionalRuleModel;
  presetOptions: SelectOption[];
  canMoveUp: boolean;
  canMoveDown: boolean;
  onChange: (next: ConditionalRuleModel) => void;
  onMoveUp: () => void;
  onMoveDown: () => void;
  onDelete: () => void;
}

export const RuleBuilderRow: React.FC<RuleBuilderRowProps> = ({
  rule,
  presetOptions,
  canMoveUp,
  canMoveDown,
  onChange,
  onMoveUp,
  onMoveDown,
  onDelete,
}) => {
  return (
    <div
      className={[
        "flex flex-wrap items-center gap-2 rounded-sm border border-border bg-surface-elevated p-2",
        rule.enabled ? "" : "opacity-55",
      ].join(" ")}
    >
      <GripVertical className="h-4 w-4 text-text-muted shrink-0" aria-hidden="true" />

      <ToggleSwitch
        checked={rule.enabled}
        onCheckedChange={(enabled) => onChange({ ...rule, enabled })}
        size="sm"
      />

      <div className="w-32">
        <SelectDropdown
          ariaLabel="Condition field"
          value={rule.field}
          onValueChange={(field) => onChange({ ...rule, field })}
          options={[
            { value: "has_alpha", label: "Has Alpha" },
            { value: "width", label: "Width (px)" },
            { value: "codec", label: "Source Codec" },
            { value: "filename", label: "Filename" },
          ]}
        />
      </div>

      <div className="w-24">
        <SelectDropdown
          ariaLabel="Condition operator"
          value={rule.operator}
          onValueChange={(operator) => onChange({ ...rule, operator })}
          options={[
            { value: "eq", label: "equals" },
            { value: "gte", label: ">=" },
            { value: "matches", label: "matches" },
          ]}
        />
      </div>

      <input
        type="text"
        aria-label="Condition value"
        value={rule.value}
        onChange={(e) => onChange({ ...rule, value: e.target.value })}
        className="h-[26px] w-28 rounded-sm border border-border-input bg-surface-inset px-2 font-mono text-xs text-text focus:border-accent focus:outline-none"
      />

      <span className="text-xs font-medium text-text-muted">→</span>

      <div className="min-w-[140px] flex-1">
        <SelectDropdown
          ariaLabel="Target preset"
          value={rule.presetId}
          onValueChange={(presetId) => onChange({ ...rule, presetId })}
          options={presetOptions}
        />
      </div>

      <div className="flex items-center gap-1">
        <Button
          variant="icon"
          size="sm"
          disabled={!canMoveUp}
          aria-label="Move rule up"
          onClick={onMoveUp}
        >
          <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
        </Button>
        <Button
          variant="icon"
          size="sm"
          disabled={!canMoveDown}
          aria-label="Move rule down"
          onClick={onMoveDown}
        >
          <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
        </Button>
        <Button variant="danger" size="sm" aria-label="Delete rule" onClick={onDelete}>
          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
        </Button>
      </div>
    </div>
  );
};
