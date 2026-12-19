import { useEffect, useId, useState } from "react";
import { chatInsights, chunkInsights, getSpace, messageTrace, messageVectors, spaceInsights } from "../api.js";
import { cls } from "../components/RagAtoms.jsx";
import { ConnectorsPanel } from "../components/ConnectorsPanel.jsx";
import { PipelineOverlay } from "../components/PipelineOverlay.jsx";
import { CountUp, HalfDonut, Icon, PageHead, Segmented } from "../components/Ui.jsx";
import { Rings } from "./SpacesView.jsx";

// "partial": a decomposed question where some (not all) sub-questions found no
// evidence — a real answer was generated, but not a full success. See Pipeline._retrieve.
const GATE_KEYS = ["answered", "partial", "wide-fallback", "no-match"];
const GATE_LABEL = { answered: "Answered", partial: "Partial", "wide-fallback": "Wide fallback", "no-match": "No match" };
const GATE_TONE = { answered: "accent2", partial: "doc", "wide-fallback": "neutral", "no-match": "warn" };
const GATE_FILL = { answered: "#141414", partial: "#77766F", "wide-fallback": "#C2C1BB", "no-match": "url(#ragHatchGate)" };
const STAGE_LABEL = {
  cache: "Cache check", decompose: "Decomposition", embed: "Embed", route: "Route",
  hybrid: "Hybrid search", rerank: "Rerank", sufficiency_check: "Sufficiency", gate: "Gate",
  retry: "Retry", compress: "Compression", generate: "Generation",
};
const HEAT = ["#E3E2DD", "#C6C5BF", "#98978F", "#5E5D58", "#141414"];

export function fmtMs(ms) {
  if (ms == null) return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

export function fmtPct(x) {
  return `${Math.round((x || 0) * 100)}%`;
}

export function fmtK(n) {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(Math.round(n));
}

export function fmtDateShort(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function avg(vals) {
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
}

function halves(vals) {
  const half = Math.floor(vals.length / 2) || 1;
  return [avg(vals.slice(0, half)), avg(vals.slice(-half))];
}

// First-half vs second-half average as a fraction change — the "which way is this
// trending" signal on every KPI. Null = no baseline (first half averaged 0), shown as
// "new" rather than a fake four-digit percentage.
function trendDelta(vals) {
  if (vals.length < 2) return null;
  const [first, second] = halves(vals);
  if (first === 0) return second === 0 ? 0 : null;
  return (second - first) / Math.abs(first);
}

function DeltaBadge({ delta, goodWhenUp = true }) {
  if (delta == null) return <span className="rag-delta rag-delta--flat">new</span>;
  const up = delta >= 0;
  const good = Math.abs(delta) < 0.005 ? null : up === goodWhenUp;
  return (
    <span className={cls("rag-delta", good === true && "rag-delta--good", good === false && "rag-delta--bad")}>
      {up ? "▲" : "▼"} {Math.round(Math.abs(delta) * 100)}%
    </span>
  );
}

function ChartTooltip({ leftPct, topPct, children }) {
  return (
    <div className="rag-chart-tooltip" style={{ left: `${leftPct}%`, top: `${topPct}%` }}>
      {children}
    </div>
  );
}

// tone: dark | light | grey | grey2. Null days (no questions) are dropped before the
// bars/delta so a sparse history doesn't read as "trending toward zero".
export function KpiCard({ tone = "light", label, value, series, deltaNote, goodWhenUp, linkLabel, onLink }) {
  const vals = series.filter((v) => v != null);
  const bars = vals.slice(-12);
  const max = Math.max(...bars, 0) || 1;
  return (
    <article className={cls("rag-stat-card", `rag-stat-card--${tone}`)}>
      <div className="rag-stat-card__label">{label}</div>
      <div className="rag-stat-card__mid">
        <div>
          <div className="rag-stat-card__value"><CountUp value={value} /></div>
          {series.length > 0 && (
            <div className="rag-stat-card__sub">
              <DeltaBadge delta={trendDelta(vals)} goodWhenUp={goodWhenUp} />
              <span>{deltaNote}</span>
            </div>
          )}
        </div>
        <span className="rag-minibars rag-minibars--thin" aria-hidden="true">
          {bars.map((v, i) => (
            <span
              key={i} className="rag-grow-y"
              style={{ height: `${Math.max(8, (v / max) * 100)}%`, animationDelay: `${i * 0.04}s`, opacity: i === bars.length - 1 ? 1 : 0.55 }}
            />
          ))}
        </span>
      </div>
      {linkLabel && (
        <div className="rag-stat-card__foot">
          <button type="button" className="rag-underline-link" onClick={onLink}>{linkLabel}</button>
        </div>
      )}
    </article>
  );
}

function SectionHead({ title, sub, children }) {
  return (
    <div className="rag-section-head">
      <div>
        <div className="rag-section-head__title">{title}</div>
        {sub && <div className="rag-section-head__sub">{sub}</div>}
      </div>
      {children}
    </div>
  );
}

// 51 tick marks around a 200° arc; ticks up to the score light up in sequence.
function ScoreGauge({ score }) {
  const N = 50, CX = 220, CY = 200, R0 = 150, R1 = 164;
  const lit = score == null ? -1 : Math.round((score / 100) * N);
  return (
    <svg viewBox="0 0 440 250" role="img" aria-label={`Score ${score ?? "unknown"} of 100`} className="rag-gauge">
      {Array.from({ length: N + 1 }, (_, i) => {
        const a = ((190 - (i * 200) / N) * Math.PI) / 180;
        const long = i % 10 === 0;
        const r1 = long ? R1 + 10 : R1;
        return (
          <line
            key={i} x1={CX + R0 * Math.cos(a)} y1={CY - R0 * Math.sin(a)} x2={CX + r1 * Math.cos(a)} y2={CY - r1 * Math.sin(a)}
            stroke="#fff" strokeWidth="2.2" strokeLinecap="round" className="rag-gauge__tick"
            style={{ opacity: i <= lit ? 0.35 + (0.65 * i) / N : 0.1, animationDelay: `${i * 14}ms` }}
          />
        );
      })}
    </svg>
  );
}

function ScoreSection({ faithSeries, answeredShare, onOpenTraces }) {
  const vals = faithSeries.filter((v) => v != null);
  const score = vals.length ? Math.round(avg(vals) * 100) : null;
  const [first, second] = halves(vals);
  const points = vals.length >= 2 ? Math.round((second - first) * 100) : null;
  const verdict = score == null ? "Nothing to check yet" : score >= 85 ? "Well grounded" : score >= 70 ? "Mostly grounded" : "Needs attention";
  return (
    <section className="rag-card rag-card--dark rag-scorecard">
      <Rings />
      <div className="rag-scorecard__gauge">
        <div className="rag-scorecard__title">Faithfulness score<span data-tip="Share of checked answers whose every claim matched a source chunk"><Icon name="info" size={15} /></span></div>
        <div className="rag-scorecard__dial">
          <ScoreGauge score={score} />
          <div className="rag-scorecard__center">
            <div className="rag-scorecard__num">
              <span><CountUp value={score == null ? "—" : String(score)} /></span>
              {points != null && points !== 0 && <span className={cls("rag-delta", points > 0 ? "rag-delta--good" : "rag-delta--bad")}>{points > 0 ? "+" : ""}{points}</span>}
            </div>
            <div className="rag-scorecard__of">of 100 points</div>
          </div>
        </div>
      </div>
      <div className="rag-scorecard__text">
        <div className="rag-scorecard__verdict">{verdict}</div>
        <p>
          {score == null
            ? "No answers with checkable claims in this range yet."
            : `${fmtPct(answeredShare)} of questions were answered on the first pass, and ${score}% of checked answers had every claim backed by a source.`}
        </p>
        <button type="button" className="rag-underline-link rag-underline-link--lg" onClick={onOpenTraces}>
          Inspect trace sessions <Icon name="arrowRight" size={16} stroke={2} className="rag-nudge" />
        </button>
      </div>
    </section>
  );
}

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
}

// Daily total tokens as hatched pill bars; the peak day (and the hovered one) is solid.
export function TokenBars({ tokensByDay }) {
  const uid = useId().replace(/:/g, "");
  const [hover, setHover] = useState(null);
  const W = 920, X0 = 52, X1 = 908, YT = 24, YB = 270;
  const totals = tokensByDay.map((d) => d.prompt_tokens + d.completion_tokens);
  const n = totals.length;
  const step = niceStep(Math.max(...totals, 1) / 3);
  const top = step * 3;
  const y = (v) => YB - (v / top) * (YB - YT);
  const slot = (X1 - X0) / Math.max(n, 1);
  const bw = Math.min(33, slot * 0.62);
  const peak = totals.indexOf(Math.max(...totals));
  const mean = avg(totals.filter((t) => t > 0));
  const every = Math.ceil(n / 14);
  const hovered = hover != null ? tokensByDay[hover] : null;

  return (
    <div className="rag-chart-hover-wrap">
      <svg viewBox={`0 0 ${W} 310`} className="rag-tokbars" role="img" aria-label="Daily token usage">
        <defs>
          <pattern id={`h${uid}`} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="7" stroke="#B5B4AE" strokeWidth="2" />
          </pattern>
          <linearGradient id={`g${uid}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#141414" /><stop offset="1" stopColor="#4A4A4A" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3].map((k) => (
          <g key={k}>
            <line x1={X0} x2={X1} y1={y(k * step)} y2={y(k * step)} stroke="#D9D8D2" strokeDasharray={k ? "4 5" : "0"} />
            <text x={X0 - 12} y={y(k * step) + 4} textAnchor="end" className="rag-svg-label">{fmtK(k * step)}</text>
          </g>
        ))}
        {totals.map((t, i) => {
          const x = X0 + slot * i + (slot - bw) / 2;
          const solid = i === peak || i === hover;
          return (
            <g key={tokensByDay[i].date} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover((h) => (h === i ? null : h))}>
              <rect x={X0 + slot * i} y={YT} width={slot} height={YB - YT} fill="transparent" />
              {t > 0 && (
                <rect
                  x={x} y={y(t)} width={bw} height={YB - y(t)} rx={bw / 2}
                  fill={solid ? `url(#g${uid})` : `url(#h${uid})`} stroke={solid ? "none" : "#C4C3BD"}
                  className="rag-grow-y rag-tokbars__bar" style={{ animationDelay: `${i * 0.03}s` }}
                />
              )}
              {i % every === 0 && (
                <text x={x + bw / 2} y="296" textAnchor="middle" className={cls("rag-svg-label", i === hover && "rag-svg-label--on")}>
                  {fmtDateShort(tokensByDay[i].date)}
                </text>
              )}
            </g>
          );
        })}
        {mean > 0 && (
          <g className="rag-tokbars__avg">
            <line x1={X0} x2={X1} y1={y(mean)} y2={y(mean)} stroke="#6E6D67" strokeWidth="1.4" strokeDasharray="5 5" />
            <text x={X1} y={y(mean) - 7} textAnchor="end" className="rag-svg-label">avg {fmtK(mean)}</text>
          </g>
        )}
      </svg>
      {hovered && (
        <ChartTooltip leftPct={((X0 + slot * (hover + 0.5)) / W) * 100} topPct={(y(totals[hover]) / 310) * 100}>
          <div className="rag-chart-tooltip__title">{fmtDateShort(hovered.date)}</div>
          <div className="rag-chart-tooltip__row">Prompt · {hovered.prompt_tokens.toLocaleString()}</div>
          <div className="rag-chart-tooltip__row">Completion · {hovered.completion_tokens.toLocaleString()}</div>
          <div className="rag-chart-tooltip__row rag-strong">Total · {totals[hover].toLocaleString()}</div>
        </ChartTooltip>
      )}
    </div>
  );
}

const HEAT_ROWS = [["12 AM – 8 AM", 0, 8], ["8 AM – 12 PM", 8, 12], ["12 PM – 4 PM", 12, 16], ["4 PM – 12 AM", 16, 24]];
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

// Buckets question timestamps by the viewer's local weekday × time-of-day band.
export function heatCounts(isoTimes) {
  const grid = HEAT_ROWS.map(() => Array(7).fill(0));
  for (const iso of isoTimes) {
    const d = new Date(iso);
    const row = HEAT_ROWS.findIndex(([, a, b]) => d.getHours() >= a && d.getHours() < b);
    grid[row][(d.getDay() + 6) % 7] += 1; // getDay: 0 = Sunday → last column
  }
  return grid;
}

function QuestionHeatmap({ askedAt, dayCount }) {
  const grid = heatCounts(askedAt);
  const max = Math.max(1, ...grid.flat());
  return (
    <section className="rag-card rag-card--pad rag-panel rag-panel--wide">
      <SectionHead title="Questions by time" sub={`When people ask, last ${dayCount} days`}>
        <div className="rag-heat-legend" aria-hidden="true">
          Fewer{HEAT.map((c) => <span key={c} style={{ background: c }} />)}More
        </div>
      </SectionHead>
      <div className="rag-heat">
        <span />
        {DAYS.map((d) => <span key={d} className="rag-heat__day">{d}</span>)}
        {HEAT_ROWS.map(([label], r) => (
          <FragmentRow key={label} label={label} counts={grid[r]} max={max} r={r} />
        ))}
      </div>
    </section>
  );
}

function FragmentRow({ label, counts, max, r }) {
  return (
    <>
      <span className="rag-heat__band">{label}</span>
      {counts.map((c, i) => {
        const level = c ? Math.ceil((c / max) * 4) : 0;
        return (
          <span
            key={i} className="rag-heat__cell" data-tip={`${DAYS[i]} · ${c} question${c === 1 ? "" : "s"}`}
            style={{ background: HEAT[level], animationDelay: `${(r * 7 + i) * 18}ms` }}
          />
        );
      })}
    </>
  );
}

function GatePanel({ gateOutcomes }) {
  const total = GATE_KEYS.reduce((a, k) => a + (gateOutcomes[k] || 0), 0);
  const pct = (k) => (total ? (gateOutcomes[k] || 0) / total : 0);
  return (
    <section className="rag-card rag-card--pad rag-panel">
      <SectionHead title="Gate outcomes" sub={`${total} question${total === 1 ? "" : "s"}`} />
      <HalfDonut
        ariaLabel={GATE_KEYS.map((k) => `${GATE_LABEL[k]} ${fmtPct(pct(k))}`).join(", ")}
        segments={GATE_KEYS.map((k) => ({ value: gateOutcomes[k] || 0, color: GATE_FILL[k], title: `${GATE_LABEL[k]} · ${fmtPct(pct(k))}` }))}
      >
        <text x="160" y="140" textAnchor="middle" className="rag-halfdonut__num">{fmtPct(pct("answered"))}</text>
        <text x="160" y="163" textAnchor="middle" className="rag-halfdonut__sub">answered first pass</text>
      </HalfDonut>
      <div className="rag-legend">
        {GATE_KEYS.map((k) => (
          <span key={k} className="rag-legend__item">
            <span className={cls("rag-legend__dot", k === "no-match" && "rag-hatch")} style={k === "no-match" ? undefined : { background: GATE_FILL[k] }} />
            {GATE_LABEL[k]} {fmtPct(pct(k))}
          </span>
        ))}
      </div>
    </section>
  );
}

// Shared bar row: label · track · value. kind: "solid" (LLM/used) or "hatch" (local).
export function BarRow({ label, pct, value, kind = "solid", strong, delay = 0, labelWidth = 112 }) {
  return (
    <div className="rag-barrow" style={{ gridTemplateColumns: `${labelWidth}px minmax(0,1fr) 64px` }}>
      <span className={cls("rag-barrow__label", strong && "rag-strong")} title={label}>{label}</span>
      <span className="rag-track">
        <span className={cls("rag-track__fill rag-grow-x", kind === "hatch" && "rag-hatch")} style={{ width: `${Math.max(1.5, pct)}%`, animationDelay: `${delay}s` }} />
      </span>
      <span className="rag-barrow__value">{value}</span>
    </div>
  );
}

export function BarLegend({ solid, hatch }) {
  return (
    <div className="rag-legend rag-legend--inline">
      <span className="rag-legend__item"><span className="rag-legend__swatch" />{solid}</span>
      <span className="rag-legend__item"><span className="rag-legend__swatch rag-hatch" />{hatch}</span>
    </div>
  );
}

function StageLatencyPanel({ stageLatency }) {
  const maxMs = Math.max(...stageLatency.map((s) => s.avg_ms || 0), 1);
  return (
    <section id="insights-stages" className="rag-card rag-card--pad rag-panel">
      <SectionHead title="Avg latency per stage"><BarLegend solid="LLM" hatch="Local" /></SectionHead>
      <div className="rag-bars">
        {stageLatency.map((s, i) => (
          <BarRow
            key={s.stage} label={STAGE_LABEL[s.stage] || s.stage} pct={((s.avg_ms || 0) / maxMs) * 100}
            value={fmtMs(s.avg_ms)} kind={s.is_api ? "solid" : "hatch"} strong={s.avg_ms === maxMs} delay={i * 0.04}
          />
        ))}
      </div>
    </section>
  );
}

// File-level rollup of chunkInsights' per-chunk stats.
function TopFilesPanel({ chunkData }) {
  if (!chunkData || chunkData.chunks.length === 0) return null;
  const byFile = new Map();
  for (const c of chunkData.chunks) {
    const e = byFile.get(c.file_path) || { path: c.file_path, candidates: 0, used: 0, scoreSum: 0, scoreCount: 0 };
    e.candidates += c.candidate_count;
    e.used += c.used_count;
    if (c.avg_rerank_score != null) { e.scoreSum += c.avg_rerank_score; e.scoreCount += 1; }
    byFile.set(c.file_path, e);
  }
  const files = [...byFile.values()].sort((a, b) => b.candidates - a.candidates).slice(0, 6);
  return (
    <section className="rag-card rag-card--pad rag-panel">
      <SectionHead title="Most retrieved files" sub="Used / retrieved · avg rerank score" />
      <div className="rag-topfiles">
        {files.map((f, i) => (
          <div key={f.path} className="rag-topfiles__row">
            <div className="rag-topfiles__head">
              <span className="rag-strong rag-topfiles__path" title={f.path}>{f.path.split("/").pop()}</span>
              <span className="rag-dim">{f.used}/{f.candidates} · {f.scoreCount ? (f.scoreSum / f.scoreCount).toFixed(2) : "—"}</span>
            </div>
            <span className="rag-track rag-track--lg" data-tip={f.path}>
              <span className={cls("rag-track__fill rag-grow-x", i > 0 && "rag-hatch")} style={{ width: `${Math.min(100, Math.max(2, (f.used / (f.candidates || 1)) * 100))}%`, animationDelay: `${i * 0.06}s` }} />
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

function usePage(itemCount, size) {
  const [page, setPage] = useState(1);
  const totalPages = Math.max(1, Math.ceil(itemCount / size));
  return [Math.min(page, totalPages), setPage, totalPages];
}

function Pagination({ page, setPage, totalPages }) {
  if (totalPages <= 1) return null;
  return (
    <div className="rag-pagination">
      <button type="button" className="rag-text-btn" disabled={page <= 1} onClick={() => setPage(page - 1)}>‹ Prev</button>
      <span>Page {page} of {totalPages}</span>
      <button type="button" className="rag-text-btn" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>Next ›</button>
    </div>
  );
}

function ChatsTable({ chats, onSelect }) {
  const SIZE = 6;
  const [page, setPage, totalPages] = usePage(chats.length, SIZE);
  return (
    <section id="insights-chats" className="rag-card rag-table-card rag-panel">
      <div className="rag-table-card__title">Chats</div>
      <div className="rag-table-scroll">
        <table className="rag-table">
          <thead><tr><th>Chat</th><th className="r">Msgs</th><th className="r">Cache hit</th><th className="r">Avg latency</th></tr></thead>
          <tbody>
            {chats.length === 0 && <tr><td colSpan={4} className="rag-dim">No chats in this space yet.</td></tr>}
            {chats.slice((page - 1) * SIZE, page * SIZE).map((c) => (
              <tr key={c.id} className="rag-table__click" onClick={() => onSelect(c.id)}>
                <td className="rag-strong">{c.title}</td>
                <td className="r rag-mono">{c.message_count}</td>
                <td className="r"><span className="rag-chip rag-chip--good">{fmtPct(c.cache_hit_rate)}</span></td>
                <td className="r rag-mono">{fmtMs(c.avg_latency_ms)}<Icon name="chevronRight" size={15} className="rag-row-chev" /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pagination page={page} setPage={setPage} totalPages={totalPages} />
    </section>
  );
}

function ChunkExplorer({ chunkData }) {
  const SIZE = 8;
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState({ key: "candidate_count", dir: "desc" });
  const q = filter.trim().toLowerCase();
  const rows = (chunkData?.chunks || []).filter((c) => !q || c.file_path.toLowerCase().includes(q));
  rows.sort((a, b) => (sort.dir === "desc" ? b[sort.key] - a[sort.key] : a[sort.key] - b[sort.key]));
  const [page, setPage, totalPages] = usePage(rows.length, SIZE);
  if (!chunkData) return null;

  const sortBy = (key) => setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }));
  const arrow = (key) => (sort.key === key ? (sort.dir === "desc" ? " ↓" : " ↑") : "");

  return (
    <section className="rag-card rag-table-card rag-panel">
      <div className="rag-table-card__title rag-table-card__title--bar">
        <span>Chunk explorer <span className="rag-mono rag-dim rag-small">· {rows.length} of {chunkData.chunk_count}</span></span>
        <label className="rag-search">
          <Icon name="search" size={15} />
          <input placeholder="Filter chunks…" aria-label="Filter chunks" value={filter} onChange={(e) => setFilter(e.target.value)} />
        </label>
      </div>
      <div className="rag-table-scroll">
        <table className="rag-table">
          <thead>
            <tr>
              <th>Chunk</th>
              <th className="r rag-sortable" onClick={() => sortBy("candidate_count")}>Retr.{arrow("candidate_count")}</th>
              <th className="r rag-sortable" onClick={() => sortBy("used_count")}>Used{arrow("used_count")}</th>
              <th className="r">Score</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 && <tr><td colSpan={4} className="rag-dim">No chunks match this filter.</td></tr>}
            {rows.slice((page - 1) * SIZE, page * SIZE).map((c) => (
              <tr key={c.chunk_id}>
                <td className="rag-mono rag-small rag-truncate" title={c.file_path}>{c.file_path}</td>
                <td className="r rag-mono">{c.candidate_count}</td>
                <td className="r rag-mono rag-good">{c.used_count}</td>
                <td className="r rag-mono">{c.avg_rerank_score != null ? c.avg_rerank_score.toFixed(2) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pagination page={page} setPage={setPage} totalPages={totalPages} />
    </section>
  );
}

function DateRangePill({ range, minDate, maxDate, dayCount, onChange }) {
  if (!range) return null;
  return (
    <label className="rag-date-pill">
      <Icon name="calendar" size={16} />
      <input type="date" aria-label="Start date" value={range.start} min={minDate} max={range.end} onChange={(e) => onChange(e.target.value, range.end)} />
      <span className="rag-dim">–</span>
      <input type="date" aria-label="End date" value={range.end} min={range.start} max={maxDate} onChange={(e) => onChange(range.start, e.target.value)} />
      <span className="rag-dim">· {dayCount} day{dayCount === 1 ? "" : "s"}</span>
    </label>
  );
}

function addDays(iso, n) {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });

function SpaceOverview({ ctl, onOpenTraces }) {
  const { spaceData: d, chunkData, openChat, setDateRange } = ctl;
  const gateTotal = GATE_KEYS.reduce((a, k) => a + (d.gate_outcomes[k] || 0), 0);
  const tokenTotals = d.tokens_by_day.map((x) => x.prompt_tokens + x.completion_tokens);
  const tokenSum = tokenTotals.reduce((a, b) => a + b, 0);
  const span = d.range_day_count === 7 ? "7" : d.range_day_count === 14 ? "14" : "custom";
  const note = `vs earlier ${d.range_day_count}d`;

  return (
    <>
      <section aria-label="Key metrics" className="rag-stat-grid rag-stat-grid--4 rag-stagger">
        <KpiCard tone="dark" label="Cache hit rate" value={fmtPct(d.cache_hit_rate)} series={d.cache_hit_by_day.map((x) => x.hit_rate)} deltaNote={note} linkLabel="See chats" onLink={() => scrollTo("insights-chats")} />
        <KpiCard label="Avg total latency" value={fmtMs(d.avg_latency_ms)} series={d.latency_by_day.map((x) => x.avg_ms)} goodWhenUp={false} deltaNote={note} linkLabel="See stages" onLink={() => scrollTo("insights-stages")} />
        <KpiCard tone="grey" label="Tokens / day" value={fmtK(avg(tokenTotals))} series={tokenTotals} goodWhenUp={false} deltaNote={note} linkLabel="See usage" onLink={() => scrollTo("insights-tokens")} />
        <KpiCard tone="grey2" label="Decomposition rate" value={fmtPct(d.decomposition_rate)} series={d.decomposition_by_day.map((x) => x.rate)} deltaNote="multi-hop" linkLabel="See traces" onLink={onOpenTraces} />
      </section>

      <ScoreSection
        faithSeries={d.faithfulness_by_day.map((x) => x.faithful_rate)}
        answeredShare={gateTotal ? (d.gate_outcomes.answered || 0) / gateTotal : 0}
        onOpenTraces={onOpenTraces}
      />

      <section id="insights-tokens" className="rag-card rag-card--pad rag-panel">
        <SectionHead title="Token usage" sub={`${fmtK(tokenSum)} tokens across ${d.range_day_count} days`}>
          <Segmented
            label="Token range" value={span}
            options={[{ value: "7", label: "7d" }, { value: "14", label: "14d" }]}
            onChange={(v) => setDateRange(addDays(d.range_max_date, -(Number(v) - 1)), d.range_max_date)}
          />
        </SectionHead>
        <TokenBars tokensByDay={d.tokens_by_day} />
      </section>

      <div className="rag-row">
        <QuestionHeatmap askedAt={d.asked_at || []} dayCount={d.range_day_count} />
        <GatePanel gateOutcomes={d.gate_outcomes} />
      </div>
      <div className="rag-row">
        <StageLatencyPanel stageLatency={d.stage_latency} />
        <TopFilesPanel chunkData={chunkData} />
      </div>
      <div className="rag-row">
        <ChatsTable chats={d.chats} onSelect={openChat} />
        <ChunkExplorer chunkData={chunkData} />
      </div>
    </>
  );
}

function ChatDrilldown({ ctl }) {
  const { chatData, openQuestion, loadingTraceId } = ctl;
  const [filter, setFilter] = useState("");
  const [outcome, setOutcome] = useState("all");
  if (!chatData) return <p className="rag-hint rag-loading">Loading chat…</p>;

  const q = filter.trim().toLowerCase();
  const rows = chatData.questions.filter((x) => (!q || x.question.toLowerCase().includes(q)) && (outcome === "all" || x.gate_outcome === outcome));

  return (
    <>
      <section className="rag-stat-grid rag-stat-grid--3 rag-stagger">
        <KpiCard tone="dark" label="Questions" value={String(chatData.question_count)} series={[]} />
        <KpiCard label="Cache hit rate" value={fmtPct(chatData.cache_hit_rate)} series={[]} />
        <KpiCard tone="grey" label="Avg latency" value={fmtMs(chatData.avg_latency_ms)} series={[]} />
      </section>
      <div className="rag-toolbar">
        <label className="rag-search">
          <Icon name="search" size={15} />
          <input placeholder="Filter questions…" aria-label="Filter questions" value={filter} onChange={(e) => setFilter(e.target.value)} />
        </label>
        <Segmented
          label="Outcome" value={outcome} onChange={setOutcome}
          options={[{ value: "all", label: "All" }, ...GATE_KEYS.map((k) => ({ value: k, label: GATE_LABEL[k] }))]}
        />
      </div>
      <section className="rag-card rag-table-card">
        <div className="rag-table-scroll">
          <table className="rag-table">
            <thead><tr><th>Time</th><th>Question</th><th>Gate</th><th>Cache</th><th className="r">Chunks</th><th className="r">Latency</th><th className="r">Tokens in/out</th><th>Model</th></tr></thead>
            <tbody>
              {rows.length === 0 && <tr><td colSpan={8} className="rag-dim">No questions match this filter.</td></tr>}
              {rows.map((x) => (
                <tr key={x.message_id} className="rag-table__click" onClick={() => openQuestion(x)}>
                  <td className="rag-dim rag-mono rag-small">{new Date(x.asked_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td>
                  <td className="rag-truncate rag-strong">{loadingTraceId === x.message_id ? <span className="rag-loading">Loading trace…</span> : x.question}</td>
                  <td><span className={cls("rag-tag", `rag-tag--${GATE_TONE[x.gate_outcome]}`)}>{GATE_LABEL[x.gate_outcome]}</span></td>
                  <td className={x.cache_hit ? "rag-good rag-strong" : "rag-dim"}>{x.cache_hit ? "Hit" : "Miss"}</td>
                  <td className="r rag-mono">{x.cache_hit ? "—" : x.chunk_count}</td>
                  <td className="r rag-mono">{fmtMs(x.latency_ms)}</td>
                  <td className="r rag-mono">{x.tokens.prompt_tokens.toLocaleString()} / {x.tokens.completion_tokens.toLocaleString()}</td>
                  <td className="rag-mono rag-small rag-dim rag-truncate">{x.model}<Icon name="chevronRight" size={15} className="rag-row-chev" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

// Space overview ↔ one chat's question list, plus the question-detail overlay (the
// shared PipelineOverlay, with the cache fields merged onto the trace as before).
function useInsightsController(spaceId) {
  const [chatId, setChatId] = useState(null);
  const [spaceData, setSpaceData] = useState(null);
  const [chunkData, setChunkData] = useState(null);
  const [chatData, setChatData] = useState(null);
  const [error, setError] = useState(null);
  const [trace, setTrace] = useState(null);
  const [loadingTraceId, setLoadingTraceId] = useState(null);
  const [range, setRange] = useState(null);

  function refreshSpace(explicitRange) {
    setError(null);
    Promise.all([spaceInsights(spaceId, explicitRange), chunkInsights(spaceId)])
      .then(([space, chunks]) => {
        setSpaceData(space);
        setChunkData(chunks);
        setRange({ start: space.range_start, end: space.range_end });
      })
      .catch((err) => setError(err.message));
  }

  useEffect(() => {
    setChatId(null);
    setChatData(null);
    setRange(null);
    refreshSpace(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spaceId]);

  function openChat(id) {
    setChatId(id);
    setChatData(null);
    setError(null);
    chatInsights(spaceId, id).then(setChatData).catch((err) => setError(err.message));
  }

  async function openQuestion(row) {
    setLoadingTraceId(row.message_id);
    try {
      const t = await messageTrace(row.message_id);
      if (!t.meta) Object.assign(t, await messageVectors(row.message_id));
      Object.assign(t, {
        cache_hit: row.cache_hit, cache_kind: row.cache_kind,
        cache_match_question: row.cache_match_question, cache_match_score: row.cache_match_score,
      });
      setTrace(t);
    } finally {
      setLoadingTraceId(null);
    }
  }

  return {
    chatId, spaceData, chunkData, chatData, error, trace, setTrace, loadingTraceId, range,
    setDateRange: (start, end) => refreshSpace({ start, end }),
    openChat, backToSpace: () => { setChatId(null); setChatData(null); }, openQuestion,
  };
}

export function InsightsPage({ spaceId, onOpenTraces }) {
  const ctl = useInsightsController(spaceId);
  const [space, setSpace] = useState(null);
  const [sub, setSub] = useState("overview");
  const { chatId, chatData, spaceData, error, trace, setTrace, range, setDateRange, backToSpace } = ctl;

  useEffect(() => {
    getSpace(spaceId).then(setSpace).catch(() => setSpace(null));
  }, [spaceId]);

  return (
    <div className="rag-page">
      <PageHead title="Insights" sub="This space's retrieval pipeline, aggregated.">
        {spaceData && (
          <span className="rag-live-pill"><span className="rag-live-dot" /><span className="rag-mono">{spaceData.range_day_count}d pipeline live</span></span>
        )}
      </PageHead>

      <nav className="rag-crumbs" aria-label="Breadcrumb">
        <button type="button" className="rag-text-btn" onClick={backToSpace} disabled={!chatId}>{space?.name || "Space"} Insights</button>
        <Icon name="chevronRight" size={14} />
        <span className="rag-strong">{chatId ? chatData?.title || "…" : sub === "connectors" ? "Connectors" : "Overview"}</span>
      </nav>

      {!chatId && (
        <div className="rag-toolbar">
          <Segmented label="Insights section" value={sub} onChange={setSub} options={[{ value: "overview", label: "Overview" }, { value: "connectors", label: "Connectors" }]} />
          {sub === "overview" && spaceData && (
            <DateRangePill range={range} minDate={spaceData.range_min_date} maxDate={spaceData.range_max_date} dayCount={spaceData.range_day_count} onChange={setDateRange} />
          )}
          <button type="button" className="rag-pill-btn rag-pill-btn--ghost rag-pill-btn--lg rag-toolbar__end" onClick={onOpenTraces}>
            <Icon name="trace" size={16} />Open traces
          </button>
        </div>
      )}

      {error ? (
        <p className="rag-error">{error}</p>
      ) : chatId ? (
        <ChatDrilldown ctl={ctl} />
      ) : sub === "connectors" ? (
        <ConnectorsPanel spaceId={spaceId} />
      ) : !spaceData ? (
        <p className="rag-hint rag-loading">Loading insights…</p>
      ) : (
        <SpaceOverview ctl={ctl} onOpenTraces={onOpenTraces} />
      )}

      {trace && <PipelineOverlay mode="query" data={trace} title={trace.question} onClose={() => setTrace(null)} />}
    </div>
  );
}
