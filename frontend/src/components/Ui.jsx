import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { cls, tint } from "./RagAtoms.jsx";
import { flushSync } from "react-dom";
import { listSpaces } from "../api.js";

// Lucide-style strokes, inlined so they follow currentColor (and so no icon dependency).
const PATHS = {
  grid: <><rect x="3" y="3" width="7" height="7" rx="2" /><rect x="14" y="3" width="7" height="7" rx="2" /><rect x="14" y="14" width="7" height="7" rx="2" /><rect x="3" y="14" width="7" height="7" rx="2" /></>,
  chat: <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />,
  pulse: <path d="M22 12h-4l-3 9L9 3l-3 9H2" />,
  trace: <><circle cx="6" cy="19" r="3" /><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15" /><circle cx="18" cy="5" r="3" /></>,
  users: <><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" /><circle cx="9" cy="7" r="4" /><path d="M22 21v-2a4 4 0 0 0-3-3.87" /><path d="M16 3.13a4 4 0 0 1 0 7.75" /></>,
  logout: <><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" /><polyline points="16 17 21 12 16 7" /><line x1="21" x2="9" y1="12" y2="12" /></>,
  plus: <><path d="M5 12h14" /><path d="M12 5v14" /></>,
  arrowUpRight: <><path d="M7 17 17 7" /><path d="M7 7h10v10" /></>,
  arrowRight: <><path d="M5 12h14" /><path d="m12 5 7 7-7 7" /></>,
  arrowLeft: <><path d="M19 12H5" /><path d="m12 19-7-7 7-7" /></>,
  x: <><path d="M18 6 6 18" /><path d="m6 6 12 12" /></>,
  info: <><circle cx="12" cy="12" r="10" /><path d="M12 16v-4" /><path d="M12 8h.01" /></>,
  search: <><circle cx="11" cy="11" r="8" /><path d="m21 21-4.3-4.3" /></>,
  calendar: <><rect x="3" y="4" width="18" height="18" rx="2" /><path d="M16 2v4" /><path d="M8 2v4" /><path d="M3 10h18" /></>,
  stop: <rect x="6" y="6" width="12" height="12" rx="2" />,
  chevronRight: <path d="m9 18 6-6-6-6" />,
  chevronDown: <path d="m6 9 6 6 6-6" />,
  check: <path d="M20 6 9 17l-5-5" />,
  sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" /></>,
  moon: <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />,
  file: <><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z" /><polyline points="14 2 14 8 20 8" /></>,
};

export function Icon({ name, size = 18, stroke = 1.9, className }) {
  return (
    <svg
      className={cls("rag-icon", className)} width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"
    >
      {PATHS[name]}
    </svg>
  );
}

// Sift mark: rows of sources (5, 3, 1 dots) narrowing to one answer. inverse = white tile.
const MARK_DOTS = [
  ...[8, 16, 24, 32, 40].map((cx) => [cx, 14, 2.7, 0.4]),
  ...[16, 24, 32].map((cx) => [cx, 24, 3.4, 0.72]),
  [24, 34, 4.6, 1],
];

export function BrandMark({ size = 42, inverse = false }) {
  const [tile, dot] = inverse ? ["#FFFFFF", "#141414"] : ["var(--solid)", "var(--on-solid)"];
  return (
    <svg className="rag-brandmark" width={size} height={size} viewBox="0 0 48 48" role="img" aria-label="Sift">
      <rect width="48" height="48" rx="14" fill={tile} />
      {MARK_DOTS.map(([cx, cy, r, o]) => <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r={r} fill={dot} fillOpacity={o} />)}
    </svg>
  );
}

// Pill toggle whose highlight slides between options instead of jumping — used for the
// primary nav and every in-page view switch, so they all move the same way.
export function Segmented({ options, value, onChange, variant = "soft", label }) {
  const wrapRef = useRef(null);
  const [thumb, setThumb] = useState(null);

  useLayoutEffect(() => {
    const measure = () => {
      const el = wrapRef.current?.querySelector('[aria-pressed="true"]');
      setThumb(el ? { left: el.offsetLeft, width: el.offsetWidth } : null);
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (wrapRef.current) ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, [value, options.length]);

  return (
    <div ref={wrapRef} role="group" aria-label={label} className={cls("rag-seg", `rag-seg--${variant}`)}>
      {thumb && <span className="rag-seg__thumb" style={{ transform: `translateX(${thumb.left}px)`, width: thumb.width }} />}
      {options.map((o) => (
        <button
          key={o.value} type="button" aria-pressed={o.value === value}
          className={cls("rag-seg__btn", o.value === value && "rag-seg__btn--on")}
          onClick={() => onChange(o.value)}
        >
          {o.label}
          {o.count != null && <span className="rag-seg__count">{o.count}</span>}
        </button>
      ))}
    </div>
  );
}

const NUM_RE = /^([^\d-]*)(-?[\d,]*\.?\d+)(.*)$/s;

// Animates the leading number of an already-formatted value ("38.4%", "1.42s", "2,140")
// from where it was to where it is, keeping the prefix/suffix and decimals as given.
export function CountUp({ value, duration = 900 }) {
  const text = String(value);
  const m = text.match(NUM_RE);
  const target = m ? parseFloat(m[2].replace(/,/g, "")) : null;
  const [shown, setShown] = useState(target ?? 0);
  const fromRef = useRef(0);

  useEffect(() => {
    if (target == null) return;
    const from = fromRef.current;
    const start = performance.now();
    let raf;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const v = from + (target - from) * (1 - Math.pow(1 - t, 3));
      setShown(v);
      fromRef.current = v; // a new target mid-count continues from here instead of jumping back
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, duration]);

  if (!m) return text;
  const decimals = (m[2].split(".")[1] || "").length;
  const num = shown.toFixed(decimals);
  // thousands separators while counting too, not only when the end value has them (4,350 → 0)
  const grouped = m[2].includes(",") || (decimals === 0 && Math.abs(shown) >= 1000);
  const formatted = grouped ? Number(num).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) : num;
  return `${m[1]}${formatted}${m[3]}`;
}

// Which space a per-space page (Chat, Sources, Insights) is showing; switching keeps the page.
export function SpacePicker({ spaceId, onChange }) {
  const [spaces, setSpaces] = useState([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0); // keyboard-highlighted option while open
  const rootRef = useRef(null);
  const listId = useId();

  useEffect(() => {
    listSpaces()
      .then((d) => {
        setSpaces(d.spaces);
        // the shown space was deleted (e.g. in another tab): fall back to one that exists
        if (d.spaces.length && !d.spaces.some((s) => s.id === spaceId)) onChange(d.spaces[0].id);
      })
      .catch(() => setSpaces([]));
  }, [spaceId, onChange]);

  useEffect(() => {
    if (!open) return;
    const close = (e) => { if (!rootRef.current?.contains(e.target)) setOpen(false); };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [open]);

  const current = spaces.find((s) => s.id === spaceId);
  const show = () => { setActive(Math.max(0, spaces.findIndex((s) => s.id === spaceId))); setOpen(true); };
  const pick = (s) => { setOpen(false); if (s.id !== spaceId) onChange(s.id); };

  function onKeyDown(e) {
    if (!open) {
      if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) { e.preventDefault(); show(); }
      return;
    }
    if (e.key === "Escape") { e.preventDefault(); setOpen(false); }
    else if (e.key === "ArrowDown") { e.preventDefault(); setActive((i) => Math.min(spaces.length - 1, i + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); if (spaces[active]) pick(spaces[active]); }
    else if (e.key === "Tab") setOpen(false);
  }

  return (
    <div className="rag-space-picker" ref={rootRef}>
      <button
        type="button" className={cls("rag-space-picker__btn", open && "rag-space-picker__btn--open")}
        aria-haspopup="listbox" aria-expanded={open} aria-controls={listId}
        aria-activedescendant={open && spaces[active] ? `${listId}-${active}` : undefined}
        onClick={() => (open ? setOpen(false) : show())} onKeyDown={onKeyDown}
      >
        <span className="rag-space-picker__label">Space</span>
        {current && <span className="rag-space-picker__badge" style={tint(current.color)}>{current.name.trim().charAt(0).toUpperCase()}</span>}
        <span className="rag-space-picker__name">{current?.name || "…"}</span>
        <Icon name="chevronDown" size={16} className="rag-space-picker__chev" />
      </button>
      {open && (
        <ul className="rag-space-picker__menu" role="listbox" id={listId} aria-label="Space">
          {spaces.map((s, i) => (
            <li
              key={s.id} id={`${listId}-${i}`} role="option" aria-selected={s.id === spaceId}
              className={cls("rag-space-picker__opt", i === active && "rag-space-picker__opt--active")}
              onMouseEnter={() => setActive(i)} onClick={() => pick(s)}
            >
              <span className="rag-space-picker__badge" style={tint(s.color)}>{s.name.trim().charAt(0).toUpperCase()}</span>
              <span className="rag-space-picker__opt-text">
                <span className="rag-space-picker__opt-name">{s.name}</span>
                <span className="rag-space-picker__opt-meta">{s.source_count} source{s.source_count === 1 ? "" : "s"}</span>
              </span>
              {s.id === spaceId && <Icon name="check" size={16} />}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function PageHead({ title, sub, children }) {
  return (
    <div className="rag-pagehead">
      <div>
        <h1>{title}</h1>
        {sub && <p>{sub}</p>}
      </div>
      {children && <div className="rag-pagehead__actions">{children}</div>}
    </div>
  );
}

// A stretched semicircle "half-donut" of [{value, color|pattern}] segments, drawn in on mount.
export function HalfDonut({ segments, children, ariaLabel }) {
  const total = segments.reduce((a, s) => a + s.value, 0) || 1;
  const R = 112, CX = 160, CY = 150, GAP = 0.02;
  let acc = 0;
  const arcs = segments.map((s) => {
    const a0 = Math.PI + (acc / total) * Math.PI;
    acc += s.value;
    const a1 = Math.PI + (acc / total) * Math.PI - (s.value ? GAP : 0);
    const p = (a) => `${(CX + R * Math.cos(a)).toFixed(1)} ${(CY + R * Math.sin(a)).toFixed(1)}`;
    return { ...s, d: `M ${p(a0)} A ${R} ${R} 0 0 1 ${p(Math.max(a0, a1))}` };
  });
  return (
    <svg viewBox="0 0 320 170" role="img" aria-label={ariaLabel} className="rag-halfdonut">
      <defs>
        <pattern id="ragHatchGate" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill="var(--chart-hatch-bg)" /><line x1="0" y1="0" x2="0" y2="6" stroke="var(--chart-mean)" strokeWidth="2" />
        </pattern>
      </defs>
      <path d={`M ${CX - R} ${CY} A ${R} ${R} 0 0 1 ${CX + R} ${CY}`} fill="none" stroke="var(--panel-3)" strokeWidth="34" />
      {arcs.map((a, i) => a.value > 0 && (
        <path
          key={i} d={a.d} fill="none" stroke={a.color} strokeWidth="34" pathLength="1"
          className="rag-draw rag-halfdonut__arc" style={{ animationDelay: `${i * 0.12}s` }}
        >
          <title>{a.title}</title>
        </path>
      ))}
      {children}
    </svg>
  );
}

const NAV = [
  { key: "spaces", label: "Spaces", icon: "grid" },
  { key: "chat", label: "Chat", icon: "chat" },
  { key: "sources", label: "Sources", icon: "file", admin: true },
  { key: "insights", label: "Insights", icon: "pulse", admin: true },
  { key: "traces", label: "Traces", icon: "trace", admin: true },
  { key: "users", label: "Users", icon: "users", admin: true },
];

// Light/dark switch. index.html sets the starting theme; a click flips it and remembers it.
function ThemeToggle() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "light");
  function flip(e) {
    const next = theme === "dark" ? "light" : "dark";
    const apply = () => {
      document.documentElement.dataset.theme = next;
      setTheme(next);
    };
    try { localStorage.setItem("theme", next); } catch { /* storage blocked: still switches for this visit */ }
    // The new theme grows as a circle from the button; instant where unsupported or motion is reduced.
    if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return apply();
    const { left, top, width, height } = e.currentTarget.getBoundingClientRect();
    const x = left + width / 2, y = top + height / 2;
    const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    document.startViewTransition(() => flushSync(apply)).ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
        { duration: 600, easing: "cubic-bezier(.2, .8, .2, 1)", pseudoElement: "::view-transition-new(root)" },
      );
    });
  }
  const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
  return (
    <button type="button" className="rag-icon-btn" onClick={flip} aria-label={label} data-tip={label}>
      <Icon name={theme === "dark" ? "sun" : "moon"} size={17} />
    </button>
  );
}

// Top bar (brand · pill nav · log out + avatar) and the dark icon dock — the same frame
// around every signed-in page, so moving between them never re-lays-out the chrome.
export function AppShell({ current, user, onNavigate, onLogout, children }) {
  const isAdmin = user?.role === "admin";
  const items = NAV.filter((n) => !n.admin || isAdmin);
  const initials = (user?.name || "?").trim().split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();

  return (
    <div className="rag-shell">
      <header className="rag-shell__top">
        <div className="rag-shell__brand">
          <BrandMark />
          <div>
            <div className="rag-shell__brand-name">Sift</div>
            <div className="rag-shell__brand-sub">Ask your own data</div>
          </div>
        </div>
        <nav aria-label="Primary" className="rag-shell__nav">
          <Segmented
            variant="nav" label="Primary" value={current} onChange={onNavigate}
            options={items.map((n) => ({ value: n.key, label: n.label }))}
          />
        </nav>
        <div className="rag-shell__me">
          <ThemeToggle />
          <button type="button" className="rag-pill-btn rag-pill-btn--ghost" onClick={onLogout}>
            <Icon name="logout" size={16} />Log out
          </button>
          <span className="rag-shell__avatar" data-tip={`${user?.name} (${user?.role})`}>{initials}</span>
        </div>
      </header>
      <div className="rag-shell__body">
        <aside className="rag-dock" aria-label="Quick navigation">
          {items.map((n) => (
            <button
              key={n.key} type="button" aria-label={n.label} aria-current={current === n.key ? "page" : undefined}
              className={cls("rag-dock__btn", current === n.key && "rag-dock__btn--on")}
              data-tip={n.label} data-tip-side="right" onClick={() => onNavigate(n.key)}
            >
              <Icon name={n.icon} size={19} stroke={1.8} />
            </button>
          ))}
        </aside>
        <main className="rag-shell__main" key={current}>{children}</main>
      </div>
    </div>
  );
}
