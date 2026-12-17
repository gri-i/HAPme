import React from "react";

export interface MenuBarItem {
  id: string;
  label: string;
  onClick: () => void;
}

export interface MenuBarProps {
  items: MenuBarItem[];
}

export const MenuBar: React.FC<MenuBarProps> = ({ items }) => {
  return (
    <header className="flex min-h-[32px] w-full shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--td-divider)] bg-[var(--td-header)] px-2.5 py-1 select-none">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1.5 pr-2 border-r border-[var(--td-divider)]">
          <span
            className="inline-block h-2.5 w-2.5 rounded-[2px] bg-[var(--td-op-top)]"
            aria-hidden="true"
          />
          <span className="font-mono text-xs font-bold tracking-wide text-[var(--td-text)]">
            HAPme
          </span>
        </div>

        <nav aria-label="Application menu" className="flex flex-wrap items-center gap-0.5">
          {items.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={item.onClick}
              className="shrink-0 whitespace-nowrap rounded-[2px] px-2.5 py-0.5 text-xs leading-normal font-medium text-[var(--td-text)] hover:bg-[var(--td-hover)] focus-visible:outline-1 focus-visible:outline-[var(--td-select)]"
            >
              {item.label}
            </button>
          ))}
        </nav>
      </div>
    </header>
  );
};
