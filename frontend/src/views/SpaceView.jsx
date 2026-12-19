import { useEffect, useState } from "react";
import { getSpace } from "../api.js";
import { tint } from "../components/RagAtoms.jsx";
import { ChatMain, ChatSidebar, useChatController } from "../components/ChatPanel.jsx";
import { SourcesMain, SourcesSidebar, useSourcesController } from "../components/SourcesPanel.jsx";
import { PageHead, Segmented } from "../components/Ui.jsx";
import { Rings } from "./SpacesView.jsx";

export function SpaceView({ spaceId, currentUser, onOpenInsights }) {
  const [space, setSpace] = useState(null);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState("chat");
  const isAdmin = currentUser?.role === "admin";

  function refresh() {
    setError(null);
    getSpace(spaceId)
      .then(setSpace)
      .catch((err) => setError(err.message));
  }

  useEffect(refresh, [spaceId]);

  const chat = useChatController(spaceId);
  const sourcesCtl = useSourcesController(spaceId, space?.sources || [], refresh);

  if (error) {
    return (
      <div className="rag-page">
        <div className="rag-card rag-card--pad">
          <p className="rag-error">Could not load this space: {error}</p>
          <button className="rag-pill-btn" onClick={refresh}>Retry</button>
        </div>
      </div>
    );
  }
  if (!space) return <p className="rag-hint rag-loading">Loading space…</p>;

  const indexing = space.sources.filter((s) => s.status === "ingesting" || s.status === "pending");
  const tabs = [
    { value: "chat", label: "Chat" },
    ...(isAdmin ? [{ value: "sources", label: "Sources" }, { value: "insights", label: "Insights" }] : []),
  ];

  return (
    <div className="rag-page">
      <PageHead title="Workspace" sub="Ask questions across the sources in this space.">
        {tabs.length > 1 && (
          <Segmented
            label="Space sections" options={tabs} value={tab}
            onChange={(v) => (v === "insights" ? onOpenInsights() : setTab(v))}
          />
        )}
      </PageHead>

      <div className="rag-workspace">
        <div className="rag-workspace__side rag-stagger">
          <aside className="rag-card rag-card--pad rag-workspace__space">
            <div className="rag-workspace__space-head">
              <span className="rag-space-card__avatar" style={tint(space.color)}>{space.name.trim().charAt(0).toUpperCase() || "?"}</span>
              <div>
                <h2>{space.name}</h2>
                <div className="rag-mono rag-dim rag-small">{space.sources.length} source{space.sources.length === 1 ? "" : "s"}</div>
              </div>
            </div>
            {tab === "chat" ? <ChatSidebar {...chat} /> : <SourcesSidebar {...sourcesCtl} />}
          </aside>

          {indexing.length > 0 && (
            <aside className="rag-card rag-card--dark rag-card--pad rag-index-status">
              <Rings />
              <div className="rag-index-status__title"><span className="rag-live-dot" />Index status</div>
              <div className="rag-index-status__text">
                {indexing[0].name} {indexing.length > 1 ? `and ${indexing.length - 1} more are` : "is"} still indexing.
              </div>
              <span className="rag-meter rag-meter--dark rag-meter--busy"><span className="rag-meter__fill" /></span>
              {isAdmin && tab !== "sources" && (
                <button type="button" className="rag-pill-btn rag-pill-btn--white" onClick={() => setTab("sources")}>Open sources</button>
              )}
            </aside>
          )}
        </div>

        <div className="rag-workspace__main">
          {tab === "chat" ? <ChatMain {...chat} /> : <SourcesMain {...sourcesCtl} isAdmin={isAdmin} />}
        </div>
      </div>
    </div>
  );
}
