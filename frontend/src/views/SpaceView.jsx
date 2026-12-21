import { useEffect, useState } from "react";
import { getSpace } from "../api.js";
import { ChatMain, ChatSidebar, useChatController } from "../components/ChatPanel.jsx";
import { SourcesMain, SourcesSidebar, useSourcesController } from "../components/SourcesPanel.jsx";
import { PageHead, SpacePicker } from "../components/Ui.jsx";

// One space, shown as either its Chat page or its Sources page (section = "chat" | "sources").
export function SpaceView({ spaceId, section, currentUser, onSpaceChange, onOpenSources }) {
  const [space, setSpace] = useState(null);
  const [error, setError] = useState(null);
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

  const head = (
    <PageHead
      title={section === "chat" ? "Chat" : "Sources"}
      sub={section === "chat" ? "Ask questions across this space's sources" : "Repos, docs, and PDFs this space answers from"}
    >
      <SpacePicker spaceId={spaceId} onChange={onSpaceChange} />
    </PageHead>
  );

  if (error) {
    return (
      <div className="rag-page">
        {head}
        <div className="rag-card rag-card--pad">
          <p className="rag-error">Could not load this space: {error}</p>
          <button className="rag-pill-btn" onClick={refresh}>Retry</button>
        </div>
      </div>
    );
  }
  if (!space) return <div className="rag-page">{head}<p className="rag-hint rag-loading">Loading space…</p></div>;

  const indexing = space.sources.filter((s) => s.status === "ingesting" || s.status === "pending");

  return (
    <div className="rag-page">
      {head}
      <div className="rag-workspace">
        <div className="rag-workspace__side rag-stagger">
          <aside className="rag-card rag-card--pad rag-workspace__space">
            {section === "chat" ? <ChatSidebar {...chat} /> : <SourcesSidebar {...sourcesCtl} />}
          </aside>

          {section === "chat" && indexing.length > 0 && (
            <aside className="rag-card rag-card--dark rag-card--pad rag-index-status">
              <div className="rag-index-status__title"><span className="rag-live-dot" />Index status</div>
              <div className="rag-index-status__text">
                {indexing[0].name} {indexing.length > 1 ? `and ${indexing.length - 1} more are` : "is"} still indexing
              </div>
              <span className="rag-meter rag-meter--dark rag-meter--busy"><span className="rag-meter__fill" /></span>
              {isAdmin && (
                <button type="button" className="rag-pill-btn rag-pill-btn--white" onClick={onOpenSources}>Open sources</button>
              )}
            </aside>
          )}
        </div>

        <div className="rag-workspace__main">
          {section === "chat" ? <ChatMain {...chat} /> : <SourcesMain {...sourcesCtl} isAdmin={isAdmin} />}
        </div>
      </div>
    </div>
  );
}
