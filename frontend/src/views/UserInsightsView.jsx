import { useEffect, useState } from "react";
import { userInsights } from "../api.js";
import { RagTag, tint } from "../components/RagAtoms.jsx";
import { Icon, PageHead, Segmented } from "../components/Ui.jsx";
import { BarRow, KpiCard, TokenBars, fmtDateShort, fmtPct } from "./InsightsView.jsx";

const TURNS_PAGE_SIZE = 8;
const RANGE_OPTIONS = [7, 14, 30].map((d) => ({ value: d, label: `${d}d` }));

function avg(vals) {
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
}

const GATE_KEYS = ["answered", "partial", "wide-fallback", "no-match"];
const GATE_LABEL = { answered: "Answered", partial: "Partial", "wide-fallback": "Wide fallback", "no-match": "No match" };
const GATE_COLOR = { answered: "var(--chart-lead)", partial: "var(--chart-2)", "wide-fallback": "var(--chart-3)", "no-match": "var(--chart-bad)" };
const GATE_PCT_FIELD = { answered: "answered_pct", partial: "partial_pct", "wide-fallback": "wide_fallback_pct", "no-match": "no_match_pct" };

// Discrete per-day stacked bars, not an interpolated band — a band would draw a straight
// edge across days with zero questions, implying a change that never happened. A day
// with no questions is a genuine gap.
function QuestionOutcomesChart({ gateOutcomesByDay }) {
  const active = gateOutcomesByDay.filter((d) => d.total);
  const share = (k) => (active.length ? avg(active.map((d) => d[GATE_PCT_FIELD[k]] || 0)) : 0);
  return (
    <section className="rag-card rag-card--pad rag-panel">
      <div className="rag-section-head"><div className="rag-section-head__title">Question outcomes</div></div>
      <div className="rag-legend rag-legend--left">
        {GATE_KEYS.map((k) => (
          <span key={k} className="rag-legend__item"><span className="rag-legend__dot" style={{ background: GATE_COLOR[k] }} />{GATE_LABEL[k]} {fmtPct(share(k))}</span>
        ))}
      </div>
      {active.length === 0 ? (
        <p className="rag-hint">Not enough data yet.</p>
      ) : (
        <div className="rag-outcomes">
          {gateOutcomesByDay.map((d, i) => (
            <span key={d.date} className="rag-outcomes__col" data-tip={d.total ? `${fmtDateShort(d.date)} · ${d.total}q` : `${fmtDateShort(d.date)} · none`}>
              {d.total > 0 && GATE_KEYS.map((k) => (d[GATE_PCT_FIELD[k]] || 0) > 0 && (
                <span key={k} className="rag-grow-y" style={{ height: `${d[GATE_PCT_FIELD[k]] * 100}%`, background: GATE_COLOR[k], animationDelay: `${i * 0.03}s` }} />
              ))}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}

function MostActiveSpaces({ bySpace }) {
  const max = Math.max(...bySpace.map((s) => s.question_count), 1);
  return (
    <section className="rag-card rag-card--pad rag-panel">
      <div className="rag-section-head"><div className="rag-section-head__title">Most active spaces</div></div>
      {bySpace.length === 0 ? (
        <p className="rag-hint">No activity yet.</p>
      ) : (
        <div className="rag-bars">
          {bySpace.map((s, i) => (
            <BarRow key={s.space_id} label={s.space_name} pct={(s.question_count / max) * 100} value={`${s.question_count}q`} kind={i ? "hatch" : "solid"} delay={i * 0.05} labelWidth={130} />
          ))}
        </div>
      )}
    </section>
  );
}

export function UserInsightsView({ userId, onBack }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [rangeDays, setRangeDays] = useState(14);
  const [turnsPage, setTurnsPage] = useState(0);

  function load(days, page) {
    setError(null);
    const end = new Date();
    const start = new Date(end.getTime() - (days - 1) * 86400000);
    const range = { start: start.toISOString().slice(0, 10), end: end.toISOString().slice(0, 10) };
    userInsights(userId, range, { turns_offset: page * TURNS_PAGE_SIZE, turns_limit: TURNS_PAGE_SIZE })
      .then(setData)
      .catch((err) => setError(err.message));
  }

  useEffect(() => {
    load(rangeDays, 0);
    setTurnsPage(0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);

  function setRange(days) {
    setRangeDays(days);
    setTurnsPage(0);
    load(days, 0);
  }

  function goToPage(p) {
    setTurnsPage(p);
    load(rangeDays, p);
  }

  if (error) return <p className="rag-error">{error}</p>;
  if (!data) return <p className="rag-hint rag-loading">Loading activity…</p>;

  const { user } = data;
  const tokenTotals = data.tokens_by_day.map((d) => d.prompt_tokens + d.completion_tokens);
  const avgTokenSeries = data.tokens_by_day.map((d, i) => {
    const q = data.questions_by_day[i].total;
    return q ? Math.round((d.prompt_tokens + d.completion_tokens) / q) : null;
  });
  const faithful = data.faithfulness_by_day.map((d) => d.faithful_rate);
  const totalTurnPages = Math.max(1, Math.ceil(data.turns_total / TURNS_PAGE_SIZE));

  return (
    <div className="rag-page">
      <PageHead title="Activity overview" sub={`${user.name} · ${fmtDateShort(data.range_start)} – ${fmtDateShort(data.range_end)} · ${rangeDays} days`}>
        <button type="button" className="rag-pill-btn rag-pill-btn--ghost" onClick={onBack}><Icon name="arrowLeft" size={16} />Users</button>
        <Segmented label="Range" options={RANGE_OPTIONS} value={rangeDays} onChange={setRange} />
      </PageHead>

      <div className="rag-workspace">
        <div className="rag-workspace__side rag-stagger">
          <aside className="rag-card rag-card--pad rag-identity">
            <span className="rag-space-card__avatar rag-space-card__avatar--lg" style={tint("accent")}>{user.name.trim().charAt(0).toUpperCase() || "?"}</span>
            <div>
              <h2>{user.name}</h2>
              <div className="rag-dim rag-small">{user.email}</div>
            </div>
            <RagTag tone={user.role === "admin" ? "doc" : "neutral"}>{user.role}</RagTag>
            <div className="rag-dim rag-small">Member since {new Date(user.created_at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })}</div>
            <div className="rag-eyebrow">Spaces access</div>
            <div className="rag-chips">
              {data.assigned_spaces.length === 0
                ? <span className="rag-dim rag-small">No spaces assigned yet</span>
                : data.assigned_spaces.map((s) => <span key={s.space_id} className="rag-chip">{s.space_name}</span>)}
            </div>
          </aside>
        </div>

        <div className="rag-workspace__main rag-stack">
          <section className="rag-stat-grid rag-stat-grid--4 rag-stagger">
            <KpiCard tone="dark" label="Total tokens" value={data.total_tokens.toLocaleString()} series={tokenTotals} goodWhenUp={false} deltaNote="vs earlier" />
            <KpiCard label="Questions asked" value={String(data.question_count)} series={data.questions_by_day.map((d) => d.total)} deltaNote="vs earlier" />
            <KpiCard tone="grey" label="Avg tokens / question" value={Math.round(data.avg_tokens_per_question).toLocaleString()} series={avgTokenSeries} goodWhenUp={false} deltaNote="vs earlier" />
            <KpiCard tone="grey2" label="Faithfulness" value={fmtPct(avg(faithful.filter((v) => v != null)))} series={faithful} deltaNote="fully supported" />
          </section>

          <section className="rag-card rag-card--pad">
            <div className="rag-section-head">
              <div>
                <div className="rag-section-head__title">Token usage</div>
                <div className="rag-section-head__sub">{data.total_tokens.toLocaleString()} tokens · cache hit {fmtPct(data.cache_hit_rate)}</div>
              </div>
            </div>
            <TokenBars tokensByDay={data.tokens_by_day} />
          </section>

          <div className="rag-row">
            <QuestionOutcomesChart gateOutcomesByDay={data.gate_outcomes_by_day} />
            <MostActiveSpaces bySpace={data.by_space} />
          </div>

          <section className="rag-card rag-table-card">
            <div className="rag-table-card__title">Recent questions</div>
            <div className="rag-table-scroll">
              <table className="rag-table">
                <thead><tr><th>Question</th><th>Space</th><th>When</th><th className="r">Tokens in/out</th><th>Cache</th></tr></thead>
                <tbody>
                  {data.turns.length === 0 && <tr><td colSpan={5} className="rag-dim">No questions in this range.</td></tr>}
                  {data.turns.map((t) => (
                    <tr key={`${t.chat_id}-${t.created_at}`}>
                      <td className="rag-truncate rag-strong">{t.question}</td>
                      <td className="rag-dim">{t.space_name}</td>
                      <td className="rag-dim rag-small">{new Date(t.created_at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</td>
                      <td className="r rag-mono">{t.prompt_tokens.toLocaleString()} / {t.completion_tokens.toLocaleString()}</td>
                      <td>{t.cache_hit ? <span className="rag-chip rag-chip--good">hit</span> : <span className="rag-dim">—</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {totalTurnPages > 1 && (
              <div className="rag-pagination">
                <button type="button" className="rag-text-btn" disabled={turnsPage <= 0} onClick={() => goToPage(turnsPage - 1)}>‹ Prev</button>
                <span>Page {turnsPage + 1} of {totalTurnPages}</span>
                <button type="button" className="rag-text-btn" disabled={turnsPage + 1 >= totalTurnPages} onClick={() => goToPage(turnsPage + 1)}>Next ›</button>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
