import { type Dim, type Key } from "../types";
import { DIM_LABEL, fmtValue, nearest, sortValues, type SubsetOption } from "../data";

interface Props<T extends { key: Partial<Key> }> {
  items: T[];
  dims: Dim[];
  current: Partial<Key>;
  onPick: (item: T) => void;
  weight: (t: T) => number;
  hasNew: (t: T) => boolean;
  optionsFor?: (dim: Dim, values: (string | null)[]) => SubsetOption[] | undefined;
  bare?: boolean;
}

const MAX_CHIPS = 9;

export function Facets<T extends { key: Partial<Key> }>({ items, dims, current, onPick, weight, hasNew, optionsFor, bare }: Props<T>) {
  if (!dims.length) return null;
  return (
    <div className={bare ? "facets-bare" : "facets"}>
      {dims.map((dim) => {
        const opts = optionsFor?.(dim, items.map((i) => i.key[dim] ?? null));
        const values = opts ? opts.map((o) => o.value) : sortValues(items.map((i) => i.key[dim] ?? null));
        const targets = values.map((v) => ({ v, ...nearest(items, current, dim, v, dims, weight) }));
        const cur = current[dim] ?? null;
        const option = (i: number) => {
          const t = targets[i];
          const depth = opts?.[i].depth ?? 0;
          return (
            <option key={i} value={i}>
              {"\u2003".repeat(depth)}
              {depth ? "↳ " : ""}
              {fmtValue(dim, t.v)}
              {t.item && hasNew(t.item) ? "  •" : ""}
            </option>
          );
        };
        const pick = (e: React.ChangeEvent<HTMLSelectElement>) => {
          const t = targets[Number(e.target.value)];
          if (t?.item) onPick(t.item);
        };
        const groups = opts ? [...new Set(opts.map((o) => o.group))] : [];
        return (
          <div className="facet" key={dim}>
            <span className="facet-label">{DIM_LABEL[dim]}</span>
            {opts ? (
              <select className="facet-select" value={String(values.indexOf(cur))} onChange={pick}>
                {groups.map((g) =>
                  g ? (
                    <optgroup key={g} label={g}>
                      {opts.map((o, i) => (o.group === g ? option(i) : null))}
                    </optgroup>
                  ) : (
                    opts.map((o, i) => (o.group === g ? option(i) : null))
                  ),
                )}
              </select>
            ) : values.length > MAX_CHIPS ? (
              <select className="facet-select" value={String(values.indexOf(cur))} onChange={pick}>
                {targets.map((t, i) => (
                  <option key={i} value={i}>
                    {fmtValue(dim, t.v)}
                    {t.item && hasNew(t.item) ? "  •" : ""}
                  </option>
                ))}
              </select>
            ) : (
              <div className="chips">
                {targets.map((t) => (
                  <button
                    key={String(t.v)}
                    className={`chip${t.v === cur ? " on" : ""}${t.exact ? "" : " far"}`}
                    onClick={() => t.item && onPick(t.item)}
                    title={t.exact ? undefined : "Switches other selectors too"}
                  >
                    {fmtValue(dim, t.v)}
                    {t.item && hasNew(t.item) && <span className="new-dot" aria-label="has new results" />}
                  </button>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
