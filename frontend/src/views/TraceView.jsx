import { useEffect, useMemo, useState } from "react";
import { listMessages, messageTrace, traceSessions } from "../api.js";
import { cls, RagTag, timeAgo } from "../components/RagAtoms.jsx";
import { CountUp, Icon, PageHead } from "../components/Ui.jsx";
import { BarLegend, BarRow, fmtMs } from "./InsightsView.jsx";
import { RetrievalSections, retrievalStagesFor } from "./RetrievalView.jsx";

// Admin dashboard: every chat (session) -> its questions in order -> one question's full
// trace: each LLM call with the exact messages it was sent and what it replied, the history,
// the prompts, per-stage timings and the retrieval stages. No vector-space plots.

// The chat's messages, paired into turns: a user question and the assistant reply after it.
function toTurns(messages) {
  const turns = [];
  for (const m of messages) {
    if (m.role === "user") turns.push({ question: m, answer: null });
    else if (turns.length && !turns[turns.length - 1].answer) turns[turns.length - 1].answer = m;
  }
  return turns;
}

// The single word the header shows for how this answer came out.
function gateOf(trace) {
  if (trace.answer?.error) return ["Error", "bad"];
  if (trace.meta) return ["Meta", "neutral"];
  if (trace.wide_fallback) return ["Wide fallback", "neutral"];
  if (trace.sufficiency === "partial") return ["Partial", "neutral"];
  if (!trace.live_data_tool && !trace.report_tool && !(trace.final_chunks || []).length) return ["No match", "bad"];
  return ["Answered", "good"];
}

function TextBlock({ label, sub, text, open = false }) {
  if (text == null || text === "") return null;
  const body = typeof text === "string" ? text : JSON.stringify(text, null, 2);
  return (
    <details className="rag-trace__block" open={open}>
      <summary>
        <span className="rag-trace__block-label"><Icon name="chevronRight" size={15} className="rag-chev" />{label}{sub && <span className="rag-dim"> {sub}</span>}</span>
        <span className="rag-mono rag-dim rag-small">{body.length.toLocaleString()} chars</span>
      </summary>
      <pre className="rag-trace__pre">{body}</pre>
    </details>
  );
}

// Plain names for the code that made each LLM call (trace.llm_calls[].step is
// "module.Class.method"); the code name stays available as a tooltip.
const CALL_NAMES = {
  "QueryDecomposer.decompose": "Understand the question",
  "StandaloneRewriter.rewrite": "Rewrite follow-up as a full question",
  "QueryDecomposer.resolve_hop": "Plan the next search step",
  "QueryDecomposer.rewrite_for_retry": "Rephrase for a second search",
  "BroadIntentClassifier.is_broad": "Check if it needs the whole source",
  "SufficiencyChecker.check": "Check the passages are enough",
  "Compressor.compress_batch": "Trim passages to what matters",
  "AnswerGenerator.answer": "Write the answer",
  "AnswerGenerator.answer_stream": "Write the answer",
  "ClaimAttributor.attribute": "Match claims to sources",
  "ClaimAttributor.verify": "Match claims to sources",
  "FaithfulnessChecker.check": "Fact-check the answer",
  "ConversationMemory.extract": "Remember key facts from the chat",
  "Pipeline.answer_meta": "Reply about the chat itself",
  "Pipeline._try_live_data_answer": "Answer from live data",
  "ReportWindowResolver.resolve": "Work out the report time range",
};

// Pipeline order of the timed stages, and which stage each LLM call runs inside.
const STAGE_ORDER = ["decompose", "cache", "embed", "route", "hybrid", "rerank", "gate", "sufficiency_check", "retry", "compress", "generate"];
const CALL_STAGE = {
  QueryDecomposer: "decompose", StandaloneRewriter: "decompose", ReportWindowResolver: "decompose",
  BroadIntentClassifier: "gate", SufficiencyChecker: "sufficiency_check", Compressor: "compress",
  AnswerGenerator: "generate", ClaimAttributor: "generate",
};
const callStage = (step = "") => (step.endsWith(".rewrite_for_retry") ? "retry" : CALL_STAGE[step.split(".").slice(-2)[0]]);
// unknown stages and calls with no stage (fact-check, memory) go last, in recorded order
const rank = (stage) => (STAGE_ORDER.includes(stage) ? STAGE_ORDER.indexOf(stage) : STAGE_ORDER.length);

function callName(step = "") {
  const key = step.split(".").slice(-2).join(".");
  // unknown step (a new call site): humanize the method name rather than show raw code
  return CALL_NAMES[key] || key.split(".").pop().replace(/^_+/, "").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

function LlmCall({ call, index }) {
  const u = call.usage;
  return (
    <details className={cls("rag-trace__call", call.error && "rag-trace__call--error")}>
      <summary>
        <span className="rag-trace__call-name">
          <Icon name="chevronRight" size={15} className="rag-chev" />
          <strong data-tip={call.step.split(".").slice(-2).join(".")}>{index + 1} · {callName(call.step)}</strong>
          <span className="rag-dim">{call.model}</span>
          {call.error && <RagTag tone="warn">failed</RagTag>}
        </span>
        <span className="rag-dim">{u ? `${(u.prompt_tokens ?? 0).toLocaleString()} / ${(u.completion_tokens ?? 0).toLocaleString()} tokens · ` : ""}{fmtMs(call.ms)}</span>
      </summary>
      <div className="rag-trace__call-body">
        <div className="rag-trace__label">Sent to the LLM ({call.messages.length} message{call.messages.length === 1 ? "" : "s"})</div>
        {call.messages.map((m, i) => (
          <TextBlock key={i} label={`${i + 1}. ${m.role}`} text={m.content} open={m.role !== "system"} />
        ))}
        <div className="rag-trace__label">LLM replied</div>
        {call.error ? <p className="rag-error">{call.error}</p> : <pre className="rag-trace__pre rag-trace__pre--reply">{call.reply || "(empty)"}</pre>}
      </div>
    </details>
  );
}

function TraceDetail({ turn, index }) {
  const [trace, setTrace] = useState(null);
  const [error, setError] = useState(null);
  const answerId = turn.answer?.id;
  const hasTrace = !!turn.answer?.has_trace;

  useEffect(() => {
    setTrace(null);
    setError(null);
    if (!answerId || !hasTrace) return;
    messageTrace(answerId).then(setTrace).catch((e) => setError(e.message));
  }, [answerId, hasTrace]);

  const calls = useMemo(() => trace?.llm_calls || [], [trace]);
  const timeRows = useMemo(() => {
    if (!trace) return [];
    // these stage timers just wrap LLM calls listed below; showing both counts the time twice
    const wrapped = new Set(calls.map((c) => callStage(c.step)));
    const stages = Object.entries(trace.timings || {})
      .filter(([k]) => !wrapped.has(k))
      .map(([k, ms]) => ({ label: `stage · ${k}`, ms, at: rank(k) }));
    const llm = calls.map((c, i) => ({ label: `LLM ${i + 1} · ${callName(c.step)}`, ms: c.ms, llm: true, at: rank(callStage(c.step)) }));
    return [...stages, ...llm].sort((a, b) => a.at - b.at); // stable sort keeps call order within a stage
  }, [trace, calls]);
  const maxMs = Math.max(1, ...timeRows.map((r) => r.ms || 0));
  const visible = useMemo(
    () => (trace && !trace.meta ? Object.fromEntries(retrievalStagesFor(trace).map((s) => [s.id, true])) : {}),
    [trace],
  );
  const [gate, gateTone] = trace ? gateOf(trace) : [null];

  return (
    <div className="rag-trace__detail rag-stagger" key={turn.question.id}>
      <header className="rag-card rag-card--dark rag-trace__hero">
        <div className="rag-trace__hero-q">
          <span className="rag-qbadge rag-qbadge--white">Q{index + 1}</span>
          <h2>{turn.question.content}</h2>
        </div>
        <div className="rag-mono rag-trace__hero-date">{new Date(turn.question.created_at).toLocaleString()}</div>
        {trace && (
          <>
            <div className="rag-trace__tags">
              {trace.meta && <RagTag tone="neutral">meta question — no retrieval</RagTag>}
              {turn.answer.cache_hit ? <RagTag tone="doc">cache hit{turn.answer.cache_kind ? ` · ${turn.answer.cache_kind}` : ""}</RagTag> : null}
              {trace.answer?.live_data && <RagTag tone="doc">live data</RagTag>}
              {trace.report_tool && <RagTag tone="doc">report</RagTag>}
              {trace.decompose_mode && trace.decompose_mode !== "single" && <RagTag tone="neutral">{trace.decompose_mode}</RagTag>}
            </div>
            <div className="rag-trace__stats">
              <div><span>LLM calls</span><b><CountUp value={String(calls.length)} /></b></div>
              <div><span>Tokens in</span><b><CountUp value={(trace.tokens?.prompt_tokens ?? 0).toLocaleString()} /></b></div>
              <div><span>Tokens out</span><b><CountUp value={(trace.tokens?.completion_tokens ?? 0).toLocaleString()} /></b></div>
              <div><span>Gate</span><b><span className={cls("rag-gate-pill", `rag-gate-pill--${gateTone}`)}>{gate}</span></b></div>
            </div>
          </>
        )}
      </header>

      {!turn.answer ? (
        <p className="rag-hint">No answer was saved for this question (the turn failed or was cancelled).</p>
      ) : !turn.answer.has_trace ? (
        <p className="rag-hint">This answer has no trace.</p>
      ) : error ? (
        <p className="rag-error">{error}</p>
      ) : !trace ? (
        <p className="rag-hint rag-loading">Loading trace…</p>
      ) : (
        <>
          <section className="rag-card rag-trace__texts">
            {turn.question.standalone_question && (
              <TextBlock label="Rewritten question" sub="(what retrieval searched for)" text={turn.question.standalone_question} open />
            )}
            <TextBlock label="Answer shown to the user" text={turn.answer.content} open />
            {trace.answer?.error && <p className="rag-error rag-trace__err">{trace.answer.error}</p>}
          </section>

          <section className="rag-card rag-card--pad">
            <div className="rag-section-head">
              <div className="rag-section-head__title">Time per step</div>
              <BarLegend solid="LLM call" hatch="Local stage" />
            </div>
            {timeRows.length === 0 ? (
              <p className="rag-hint">This trace was saved before per-step timing existed.</p>
            ) : (
              <div className="rag-bars">
                {timeRows.map((r, i) => (
                  <BarRow
                    key={i} label={r.label} labelWidth={300} pct={((r.ms || 0) / maxMs) * 100} value={fmtMs(r.ms)}
                    kind={r.llm ? "solid" : "hatch"} strong={r.ms === maxMs} delay={i * 0.03}
                  />
                ))}
              </div>
            )}
          </section>

          <section className="rag-card rag-card--pad">
            <h3 className="rag-card__h">Every LLM call, in order</h3>
            {calls.length === 0 ? (
              <p className="rag-hint">No LLM calls recorded for this turn{trace.llm_calls ? "" : " (older trace)"}.</p>
            ) : (
              <div className="rag-trace__calls">{calls.map((c, i) => <LlmCall key={i} call={c} index={i} />)}</div>
            )}
          </section>

          <section className="rag-card rag-trace__texts">
            <h3 className="rag-card__h rag-card__h--pad">What the answer model saw</h3>
            <TextBlock label="System prompt" text={trace.system_prompt} />
            {(trace.history || []).length === 0 ? (
              <p className="rag-hint rag-trace__err">No chat history — first question of the chat.</p>
            ) : (
              trace.history.map((h, i) => <TextBlock key={i} label={`History ${i + 1} · ${h.role}`} text={h.content} />)
            )}
            <TextBlock label="Final prompt" sub="(question + context)" text={trace.final_prompt} />
            {trace.live_data_tool && <TextBlock label="Live data fetched" text={trace.live_data_tool} />}
            {trace.report_tool && <TextBlock label="Report data fetched" text={trace.report_tool} />}
          </section>

          {!trace.meta && (
            <section className="rag-trace__steps">
              <h3 className="rag-trace__steps-title">Retrieval steps</h3>
              <RetrievalSections data={trace} visible={visible} showVectors={false} />
            </section>
          )}

          <section className="rag-card rag-trace__texts">
            <TextBlock label="Raw trace (JSON)" text={trace} />
          </section>
        </>
      )}
    </div>
  );
}

export function TraceView() {
  const [sessions, setSessions] = useState(null);
  const [error, setError] = useState(null);
  const [search, setSearch] = useState("");
  const [sessionId, setSessionId] = useState(null);
  const [turns, setTurns] = useState(null);
  const [turnIndex, setTurnIndex] = useState(null);

  useEffect(() => {
    traceSessions().then((r) => setSessions(r.sessions)).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    setTurns(null);
    setTurnIndex(null);
    if (!sessionId) return;
    listMessages(sessionId)
      .then((r) => {
        const t = toTurns(r.messages);
        setTurns(t);
        if (t.length) setTurnIndex(0);
      })
      .catch((e) => setError(e.message));
  }, [sessionId]);

  const q = search.trim().toLowerCase();
  const shown = (sessions || []).filter(
    (s) => !q || [s.title, s.space_name, s.users, s.id].some((v) => (v || "").toLowerCase().includes(q)),
  );

  return (
    <div className="rag-page">
      <PageHead title="Trace debugger" sub="Every question, step, and LLM call behind an answer" />
      {/* two steps: pick a session full width, then questions beside the trace */}
      {!sessionId ? (
        <section className="rag-card rag-card--pad rag-trace__sessions">
          <div className="rag-trace__col-head">
            <span>Sessions</span>
            {sessions && <span className="rag-count-pill rag-count-pill--sm">{sessions.length}</span>}
          </div>
          <label className="rag-search rag-search--block">
            <Icon name="search" size={15} />
            <input type="search" aria-label="Search sessions" placeholder="Search" value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
          <div className="rag-trace__list">
            {error && <p className="rag-error">{error}</p>}
            {sessions === null && !error && <p className="rag-hint rag-loading">Loading sessions…</p>}
            {sessions && shown.length === 0 && <p className="rag-hint">No sessions match.</p>}
            {shown.map((s) => (
              <button
                key={s.id} type="button" aria-current={s.id === sessionId}
                className={cls("rag-trace__session", s.id === sessionId && "rag-trace__session--active")}
                onClick={() => setSessionId(s.id)}
              >
                <span className="rag-trace__session-title">{s.title}</span>
                <span className="rag-trace__session-meta">
                  {s.space_name} · {s.users || "no user"} · {s.questions}q · {timeAgo(s.updated_at)}
                </span>
              </button>
            ))}
          </div>
        </section>
      ) : (
      <>
      <nav className="rag-crumbs" aria-label="Breadcrumb">
        <button type="button" className="rag-text-btn" onClick={() => setSessionId(null)}>
          <Icon name="arrowLeft" size={14} />All sessions
        </button>
        <Icon name="chevronRight" size={14} />
        <span className="rag-strong">{sessions?.find((s) => s.id === sessionId)?.title || "Session"}</span>
      </nav>
      <div className="rag-trace">
        <section aria-label="Session questions" className="rag-card rag-card--pad rag-trace__col">
          <div className="rag-eyebrow">Questions{turns ? ` (${turns.length})` : ""}</div>
          {turns === null ? (
            <p className="rag-hint rag-loading">Loading questions…</p>
          ) : turns.length === 0 ? (
            <p className="rag-hint">No questions in this session.</p>
          ) : (
            <div className="rag-trace__list rag-trace__list--gap">
              {turns.map((t, i) => (
                <button
                  key={t.question.id} type="button" aria-current={i === turnIndex}
                  className={cls("rag-trace__question", i === turnIndex && "rag-trace__question--active")}
                  onClick={() => setTurnIndex(i)}
                >
                  <span className="rag-qbadge">Q{i + 1}</span>
                  <span>
                    <span className="rag-trace__question-text">{t.question.content}</span>
                    <span className="rag-mono rag-dim rag-small">{new Date(t.question.created_at).toLocaleTimeString()}</span>
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>

        <div className="rag-trace__main">
          {turns && turnIndex != null ? (
            <TraceDetail turn={turns[turnIndex]} index={turnIndex} />
          ) : (
            <div className="rag-card rag-card--pad rag-trace__empty">
              <Icon name="trace" size={28} />
              <p>Click a question to see every step</p>
            </div>
          )}
        </div>
      </div>
      </>
      )}
    </div>
  );
}
