import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from "lucide-react";
import React from "react";

export type InfoBannerVariant = "info" | "warning" | "error" | "success";

export interface InfoBannerProps {
  variant?: InfoBannerVariant;
  compact?: boolean;
  onDismiss?: () => void;
  children: React.ReactNode;
  className?: string;
}

const STYLES: Record<InfoBannerVariant, { box: string; Icon: React.FC<{ className?: string }> }> = {
  info: { box: "bg-info-surface border-info text-info", Icon: Info },
  warning: { box: "bg-warning-surface border-warning text-warning", Icon: AlertTriangle },
  error: { box: "bg-danger-surface border-danger text-danger", Icon: AlertCircle },
  success: { box: "bg-success-surface border-success text-success", Icon: CheckCircle2 },
};

export const InfoBanner: React.FC<InfoBannerProps> = ({
  variant = "info",
  compact = false,
  onDismiss,
  children,
  className = "",
}) => {
  const { box, Icon } = STYLES[variant];
  const role = variant === "error" || variant === "warning" ? "alert" : "status";

  return (
    <div
      role={role}
      className={[
        "flex items-start gap-2 rounded-sm border text-xs font-medium",
        compact ? "px-2 py-1" : "px-3 py-2",
        box,
        className,
      ].join(" ")}
    >
      <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-1 leading-snug">{children}</div>
      {onDismiss && (
        <button
          type="button"
          aria-label="Dismiss notice"
          onClick={onDismiss}
          className="shrink-0 opacity-80 hover:opacity-100"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      )}
    </div>
  );
};
