import { useEffect, useRef, useState } from "react";
import type { Filter } from "../data";

export interface FilterOption {
  value: string | null;
  label: string;
  depth?: number;
  group?: string;
  hasNew?: boolean;
}

export function FilterSelect({
  label,
  options,
  value,
  onChange,
  allLabel = "All",
}: {
  label: string;
  options: FilterOption[];
  value: Filter;
  onChange: (f: Filter) => void;
  allLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  const all = options.map((o) => o.value);
  const checked = (v: string | null) => value == null || value.has(v);
  const set = (next: Set<string | null>) => {
    if (!next.size) return;
    onChange(next.size === all.length ? null : next);
  };
  const toggle = (v: string | null) => {
    const next = new Set(value ?? all);
    if (next.has(v)) next.delete(v);
    else next.add(v);
    set(next);
  };
  const chosen = options.filter((o) => checked(o.value));
  const summary = value == null ? allLabel : chosen.length === 1 ? chosen[0].label : `${chosen.length} selected`;
  let lastGroup: string | undefined;

  return (
    <div className="facet">
      <span className="facet-label">{label}</span>
      <div className="fsel" ref={ref}>
        <button className={`fsel-btn${value == null ? "" : " active"}`} onClick={() => setOpen(!open)} aria-expanded={open}>
          {summary}
          <span className="fsel-caret">▾</span>
        </button>
        {open && (
          <div className="fsel-pop" role="listbox">
            <label className="fsel-row fsel-all">
              <input type="checkbox" checked={value == null} onChange={() => onChange(null)} />
              {allLabel}
            </label>
            {options.map((o) => {
              const head = o.group && o.group !== lastGroup ? o.group : null;
              lastGroup = o.group;
              return (
                <div key={String(o.value)}>
                  {head && <div className="fsel-group">{head}</div>}
                  <div className="fsel-row" style={{ paddingLeft: 10 + (o.depth ?? 0) * 16 }}>
                    <label>
                      <input type="checkbox" checked={checked(o.value)} onChange={() => toggle(o.value)} />
                      {o.depth ? <span className="muted">↳ </span> : null}
                      {o.label}
                      {o.hasNew && <span className="new-dot" />}
                    </label>
                    <button className="fsel-only" onClick={() => set(new Set([o.value]))}>
                      only
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
