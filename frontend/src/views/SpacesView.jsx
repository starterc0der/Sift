import { useEffect, useState } from "react";
import { createSpace, deleteSpace, listSpaces } from "../api.js";
import { cls, ConfirmDialog, timeAgo, tint } from "../components/RagAtoms.jsx";
import { CountUp, Icon, PageHead } from "../components/Ui.jsx";

const COLORS = ["accent", "accent2", "doc", "warn"];

function CreateSpaceModal({ onClose, onCreated }) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [color, setColor] = useState(COLORS[0]);
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    try {
      await createSpace({ name: name.trim(), description: description.trim(), color });
      onCreated();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rag-modal-backdrop" onClick={onClose}>
      <form className="rag-modal-card" onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <h2>New space</h2>
        <label className="rag-input-card__label">Name</label>
        <input className="rag-input" value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        <label className="rag-input-card__label">Description</label>
        <input className="rag-input" value={description} onChange={(e) => setDescription(e.target.value)} />
        <label className="rag-input-card__label">Color</label>
        <div className="rag-swatches">
          {COLORS.map((c) => (
            <button
              type="button" key={c} aria-label={c} aria-pressed={color === c}
              className={cls("rag-swatch", color === c && "rag-swatch--selected")} style={tint(c)}
              onClick={() => setColor(c)}
            >
              {name.trim().charAt(0).toUpperCase() || "A"}
            </button>
          ))}
        </div>
        <div className="rag-modal-card__actions">
          <button type="button" className="rag-pill-btn rag-pill-btn--ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="rag-pill-btn" disabled={busy || !name.trim()}>
            {busy ? "Creating…" : "Create space"}
          </button>
        </div>
      </form>
    </div>
  );
}

function StatCard({ tone, label, value, sub, visual, linkLabel, onLink }) {
  return (
    <article className={cls("rag-stat-card", `rag-stat-card--${tone}`)}>
      <div className="rag-stat-card__label">{label}</div>
      <div className="rag-stat-card__mid">
        <div>
          <div className="rag-stat-card__value"><CountUp value={value} /></div>
          <div className="rag-stat-card__sub">{sub}</div>
        </div>
        {visual}
      </div>
      {linkLabel && (
        <div className="rag-stat-card__foot">
          <button type="button" className="rag-underline-link" onClick={onLink}>{linkLabel}</button>
        </div>
      )}
    </article>
  );
}

// Concentric rings in the corner of a dark card — pure decoration, ignored by readers.
export function Rings() {
  return (
    <svg className="rag-rings" viewBox="0 0 420 230" preserveAspectRatio="xMaxYMax slice" aria-hidden="true">
      {Array.from({ length: 20 }, (_, i) => (
        <circle key={i} cx="420" cy="230" r={30 + i * 22} fill="none" stroke="#fff" strokeOpacity="0.06" strokeWidth="1.5" />
      ))}
    </svg>
  );
}

function SpaceCard({ space, dark, share, isAdmin, onOpen, onDelete }) {
  const initial = space.name.trim().charAt(0).toUpperCase() || "?";
  return (
    <article
      className={cls("rag-space-card", dark && "rag-space-card--dark")}
      onClick={() => onOpen(space.id)} role="button" tabIndex={0}
      onKeyDown={(e) => e.key === "Enter" && onOpen(space.id)}
    >
      {dark && <Rings />}
      <div className="rag-space-card__top">
        <span className="rag-space-card__avatar" style={tint(space.color)}>{initial}</span>
        <span className="rag-space-card__go" aria-hidden="true"><Icon name="arrowUpRight" size={18} stroke={2} /></span>
      </div>
      <div className="rag-space-card__body">
        <h2>{space.name}</h2>
        {space.description && <p>{space.description}</p>}
      </div>
      <div className="rag-space-card__foot">
        <span className="rag-meter" data-tip={`${Math.round(share * 100)}% of all sources`}>
          <span className="rag-meter__fill rag-grow-x" style={{ width: `${Math.max(2, share * 100)}%` }} />
        </span>
        <div className="rag-space-card__meta">
          <div className="rag-space-card__meta-left">
            <span className="rag-chip" style={tint(space.color)}>{space.source_count} source{space.source_count === 1 ? "" : "s"}</span>
            <span className="rag-mono rag-space-card__time">{timeAgo(space.updated_at)}</span>
          </div>
          {isAdmin && (
            <button
              type="button" className="rag-x-btn" aria-label={`Delete ${space.name}`}
              onClick={(e) => { e.stopPropagation(); onDelete(space.id); }}
            >
              <Icon name="x" size={16} stroke={2} />
            </button>
          )}
        </div>
      </div>
    </article>
  );
}

export function SpacesView({ currentUser, onOpen }) {
  const [spaces, setSpaces] = useState(null);
  const [error, setError] = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [deleteId, setDeleteId] = useState(null);
  const isAdmin = currentUser?.role === "admin";

  function refresh() {
    setError(null);
    listSpaces()
      .then((data) => setSpaces(data.spaces))
      .catch((err) => setError(err.message));
  }

  useEffect(refresh, []);

  async function confirmDelete() {
    await deleteSpace(deleteId);
    setDeleteId(null);
    refresh();
  }

  const totalSources = (spaces || []).reduce((a, s) => a + s.source_count, 0);
  const latest = spaces?.length ? [...spaces].sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0] : null;
  const biggest = spaces?.length ? [...spaces].sort((a, b) => b.source_count - a.source_count)[0] : null;
  const maxSources = Math.max(1, ...(spaces || []).map((s) => s.source_count));

  return (
    <div className="rag-page">
      <PageHead title="Your spaces" sub="Each space keeps its own sources and chat history">
        {spaces?.length > 0 && <span className="rag-count-pill">{spaces.length} space{spaces.length === 1 ? "" : "s"}</span>}
        {isAdmin && (
          <button type="button" className="rag-pill-btn rag-pill-btn--lg" onClick={() => setShowCreate(true)}>
            <Icon name="plus" size={17} stroke={2} />New space
          </button>
        )}
      </PageHead>

      {error ? (
        <div className="rag-card rag-card--pad">
          <p className="rag-error">Could not reach the backend: {error}</p>
          <button className="rag-pill-btn" onClick={refresh}>Retry</button>
        </div>
      ) : spaces === null ? (
        <p className="rag-hint rag-loading">Loading spaces…</p>
      ) : (
        <>
          {spaces.length > 0 && (
            <section aria-label="Overview" className="rag-stat-grid rag-stagger">
              <StatCard
                tone="dark" label="Spaces" value={String(spaces.length)} sub="each with its own sources and chats"
                visual={<span className="rag-minibars" aria-hidden="true">{[0.4, 0.6, 0.8, 1].map((h, i) => <span key={i} className="rag-grow-y" style={{ height: `${h * 100}%`, background: ["#3A3A3A", "#7A7975", "#B9B8B3", "#fff"][i], animationDelay: `${i * 0.08}s` }} />)}</span>}
                linkLabel="See all spaces" onLink={() => document.getElementById("spaces-directory")?.scrollIntoView({ behavior: "smooth" })}
              />
              <StatCard
                tone="light" label="Sources" value={String(totalSources)} sub={`repos, docs, and PDFs across ${spaces.length} space${spaces.length === 1 ? "" : "s"}`}
                visual={
                  <span className="rag-minibars" aria-hidden="true">
                    {spaces.slice(0, 6).map((s, i) => (
                      <span key={s.id} className={cls("rag-grow-y", s.id !== biggest.id && "rag-hatch")} style={{ height: `${Math.max(12, (s.source_count / maxSources) * 100)}%`, animationDelay: `${i * 0.08}s` }} />
                    ))}
                  </span>
                }
                linkLabel="See sources" onLink={() => onOpen(biggest.id)}
              />
              <StatCard
                tone="grey" label="Last activity" value={timeAgo(latest.updated_at)} sub={`in ${latest.name} · ${latest.source_count} sources`}
                visual={<span className="rag-space-card__avatar rag-space-card__avatar--lg" style={tint(latest.color)}>{latest.name.trim().charAt(0).toUpperCase()}</span>}
                linkLabel={`Open ${latest.name}`} onLink={() => onOpen(latest.id)}
              />
            </section>
          )}

          <section id="spaces-directory" aria-label="Spaces directory" className="rag-space-grid rag-stagger">
            {spaces.map((s, i) => (
              <SpaceCard
                key={s.id} space={s} dark={i === 0} share={totalSources ? s.source_count / totalSources : 0}
                isAdmin={isAdmin} onOpen={onOpen} onDelete={setDeleteId}
              />
            ))}
            {isAdmin ? (
              <button type="button" className="rag-new-card" onClick={() => setShowCreate(true)}>
                <span className="rag-new-card__plus"><Icon name="plus" size={22} stroke={2} /></span>
                <span className="rag-new-card__title">New space</span>
                <span className="rag-new-card__sub">Give it a name and a color, then add repos, docs, or PDFs.</span>
              </button>
            ) : spaces.length === 0 && (
              <p className="rag-hint">No spaces have been shared with you yet.</p>
            )}
          </section>
        </>
      )}

      {showCreate && (
        <CreateSpaceModal onClose={() => setShowCreate(false)} onCreated={() => { setShowCreate(false); refresh(); }} />
      )}
      {deleteId && (
        <ConfirmDialog
          title="Delete this space?"
          message="This deletes the space and everything in it — sources, chats, and messages."
          onCancel={() => setDeleteId(null)}
          onConfirm={confirmDelete}
        />
      )}
    </div>
  );
}
