import { useEffect, useState } from "react";
import { assignSpace, listSpaces, listUsers, unassignSpace, updateUserRole } from "../api.js";
import { cls, timeAgo, tint } from "../components/RagAtoms.jsx";
import { Icon, PageHead, Segmented } from "../components/Ui.jsx";
import { KpiCard } from "./InsightsView.jsx";

function RoleModal({ user, currentUser, onClose, onChanged }) {
  const [role, setRole] = useState(user.role);
  const [busy, setBusy] = useState(false);
  const isSelf = user.id === currentUser.id;

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    try {
      await updateUserRole(user.id, role);
      onChanged();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rag-modal-backdrop" onClick={onClose}>
      <form className="rag-modal-card" onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <h2>Change role — {user.name}</h2>
        <label className="rag-input-card__label">Role</label>
        <select className="rag-input" value={role} onChange={(e) => setRole(e.target.value)} disabled={busy}>
          <option value="user">User</option>
          <option value="admin">Admin</option>
        </select>
        {isSelf && role !== "admin" && (
          <p className="rag-error">You're changing your own role — you'll lose admin access immediately.</p>
        )}
        <div className="rag-modal-card__actions">
          <button type="button" className="rag-pill-btn rag-pill-btn--ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="rag-pill-btn" disabled={busy || role === user.role}>
            {busy ? "Saving…" : "Save"}
          </button>
        </div>
      </form>
    </div>
  );
}

function AssignSpaceModal({ user, allSpaces, onClose, onChanged }) {
  const assignedIds = new Set(user.spaces.map((s) => s.id));
  const available = allSpaces.filter((s) => !assignedIds.has(s.id));
  const [spaceId, setSpaceId] = useState(available[0]?.id || "");
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    if (!spaceId) return;
    setBusy(true);
    try {
      await assignSpace(user.id, spaceId);
      onChanged();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rag-modal-backdrop" onClick={onClose}>
      <form className="rag-modal-card" onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <h2>Assign a space — {user.name}</h2>
        {available.length === 0 ? (
          <p className="rag-hint">Already assigned to every space.</p>
        ) : (
          <>
            <label className="rag-input-card__label">Space</label>
            <select className="rag-input" value={spaceId} onChange={(e) => setSpaceId(e.target.value)} disabled={busy}>
              {available.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          </>
        )}
        <div className="rag-modal-card__actions">
          <button type="button" className="rag-pill-btn rag-pill-btn--ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="rag-pill-btn" disabled={busy || available.length === 0}>
            {busy ? "Assigning…" : "Assign"}
          </button>
        </div>
      </form>
    </div>
  );
}

const FILTERS = [
  { value: "all", label: "All" },
  { value: "admin", label: "Admins" },
  { value: "user", label: "Members" },
];

function UserRow({ user, currentUser, allSpaces, onOpenUser, onChanged }) {
  const [roleModal, setRoleModal] = useState(false);
  const [assignModal, setAssignModal] = useState(false);

  async function removeSpace(e, spaceId) {
    e.stopPropagation();
    await unassignSpace(user.id, spaceId);
    onChanged();
  }

  return (
    <div className="rag-users-table__row" onClick={() => onOpenUser(user.id)}>
      <div className="rag-users-table__name">
        <span className="rag-space-card__avatar rag-space-card__avatar--sm" style={tint("accent")}>
          {user.name.trim().charAt(0).toUpperCase() || "?"}
        </span>
        <span className="rag-users-table__name-body">
          <span className="rag-users-table__name-text">{user.name}</span>
          <span className="rag-dim">{user.email}</span>
        </span>
      </div>
      <button
        type="button"
        className={cls("rag-users-table__role", user.role === "admin" && "rag-users-table__role--admin")} data-tip="Change role"
        onClick={(e) => { e.stopPropagation(); setRoleModal(true); }}
      >
        {user.role}
      </button>
      <div className="rag-users__spaces" onClick={(e) => e.stopPropagation()}>
        {user.spaces.map((s) => (
          <span key={s.id} className="rag-users__space-chip">
            {s.name}
            <button type="button" className="rag-users__space-chip-x" aria-label={`Remove ${s.name}`} onClick={(e) => removeSpace(e, s.id)}><Icon name="x" size={12} stroke={2.4} /></button>
          </span>
        ))}
        <button type="button" className="rag-users__assign-btn" onClick={() => setAssignModal(true)}><Icon name="plus" size={12} stroke={2.4} />Add</button>
      </div>
      <span className="rag-mono rag-dim">{new Date(user.created_at).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })}</span>
      <span className="rag-mono rag-dim">{user.last_active ? timeAgo(user.last_active) : "—"}</span>
      <Icon name="chevronRight" size={15} className="rag-row-chev" />

      {roleModal && (
        <RoleModal
          user={user} currentUser={currentUser} onClose={() => setRoleModal(false)}
          onChanged={() => { setRoleModal(false); onChanged(); }}
        />
      )}
      {assignModal && (
        <AssignSpaceModal
          user={user} allSpaces={allSpaces} onClose={() => setAssignModal(false)}
          onChanged={() => { setAssignModal(false); onChanged(); }}
        />
      )}
    </div>
  );
}

export function UsersView({ currentUser, onOpenUser }) {
  const [users, setUsers] = useState(null);
  const [allSpaces, setAllSpaces] = useState([]);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("all");
  const [error, setError] = useState(null);

  function refresh() {
    setError(null);
    Promise.all([listUsers(), listSpaces()])
      .then(([u, s]) => { setUsers(u.users); setAllSpaces(s.spaces); })
      .catch((err) => setError(err.message));
  }

  useEffect(refresh, []);

  const filtered = users?.filter((u) => {
    if (roleFilter !== "all" && u.role !== roleFilter) return false;
    const q = search.trim().toLowerCase();
    return !q || u.name.toLowerCase().includes(q) || u.email.toLowerCase().includes(q);
  });

  const admins = users?.filter((u) => u.role === "admin").length || 0;
  const total = users?.length || 0;
  const spacesInUse = users ? new Set(users.flatMap((u) => u.spaces.map((s) => s.id))).size : 0;

  return (
    <div className="rag-page">
      <PageHead title="Users" sub="Manage roles and which spaces each person can access.">
        <label className="rag-search">
          <Icon name="search" size={15} />
          <input placeholder="Search users…" aria-label="Search users" value={search} onChange={(e) => setSearch(e.target.value)} />
        </label>
        <Segmented label="Role filter" options={FILTERS} value={roleFilter} onChange={setRoleFilter} />
      </PageHead>

      {error ? (
        <p className="rag-error">Could not reach the backend: {error}</p>
      ) : users === null ? (
        <p className="rag-hint rag-loading">Loading users…</p>
      ) : (
        <>
          <section className="rag-stat-grid rag-stat-grid--4 rag-stagger">
            <KpiCard tone="dark" label="Total users" value={String(total)} series={[]} />
            <KpiCard label="Admins" value={String(admins)} series={[]} />
            <KpiCard tone="grey" label="Members" value={String(total - admins)} series={[]} />
            <KpiCard tone="grey2" label="Spaces in use" value={`${spacesInUse}/${allSpaces.length}`} series={[]} />
          </section>

          <div className="rag-card rag-users-table">
            <div className="rag-users-table__head">
              <span>Name</span><span>Role</span><span>Spaces</span><span>Joined</span><span>Last active</span><span />
            </div>
            {filtered.length === 0 ? (
              <p className="rag-hint" style={{ padding: 32, textAlign: "center" }}>No users match your search.</p>
            ) : (
              <div className="rag-stagger">
                {filtered.map((u) => (
                  <UserRow
                    key={u.id} user={u} currentUser={currentUser} allSpaces={allSpaces}
                    onOpenUser={onOpenUser} onChanged={refresh}
                  />
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
