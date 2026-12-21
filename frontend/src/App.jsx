import { useEffect, useState } from "react";
import { listSpaces, logout, me } from "./api.js";
import { AppShell } from "./components/Ui.jsx";
import { InsightsPage } from "./views/InsightsView.jsx";
import { LoginView } from "./views/LoginView.jsx";
import { SpaceView } from "./views/SpaceView.jsx";
import { SpacesView } from "./views/SpacesView.jsx";
import { TraceView } from "./views/TraceView.jsx";
import { UserInsightsView } from "./views/UserInsightsView.jsx";
import { UsersView } from "./views/UsersView.jsx";
import "./App.css";

// Screens switched by plain state rather than a router — nothing here needs a
// shareable URL or browser back-button support at this scale.
const PER_SPACE = ["chat", "sources", "insights"];

export default function App() {
  const [currentUser, setCurrentUser] = useState(undefined); // undefined = still checking
  const [screen, setScreen] = useState("spaces"); // nav key, or "user-detail"
  const [spaceId, setSpaceId] = useState(null); // the space Chat/Sources/Insights show
  const [userDetailId, setUserDetailId] = useState(null);

  useEffect(() => {
    me()
      .then(setCurrentUser)
      .catch(() => setCurrentUser(null));
  }, []);

  if (currentUser === undefined) return null; // avoid a login-screen flash while checking
  if (currentUser === null) return <LoginView onAuthed={setCurrentUser} />;

  function navigate(key) {
    // Chat/Sources/Insights are about one space: the last one opened, else the first one.
    if (PER_SPACE.includes(key) && !spaceId) {
      listSpaces().then(({ spaces }) => {
        if (!spaces.length) return setScreen("spaces");
        setSpaceId(spaces[0].id);
        setScreen(key);
      });
      return;
    }
    setScreen(key);
  }

  function openSpace(id, key = "chat") {
    setSpaceId(id);
    setScreen(key);
  }

  const nav = screen === "user-detail" ? "users" : screen;
  let page;
  if (screen === "chat" || screen === "sources") {
    page = (
      // keyed so switching space or section starts from a fresh chat/sources state
      <SpaceView
        key={`${screen}:${spaceId}`} spaceId={spaceId} section={screen} currentUser={currentUser}
        onSpaceChange={setSpaceId} onOpenSources={() => setScreen("sources")}
      />
    );
  } else if (screen === "insights") page = <InsightsPage key={spaceId} spaceId={spaceId} onSpaceChange={setSpaceId} onOpenTraces={() => setScreen("traces")} />;
  else if (screen === "traces") page = <TraceView />;
  else if (screen === "users") page = <UsersView currentUser={currentUser} onOpenUser={(id) => { setUserDetailId(id); setScreen("user-detail"); }} />;
  else if (screen === "user-detail") page = <UserInsightsView userId={userDetailId} onBack={() => setScreen("users")} />;
  else page = <SpacesView currentUser={currentUser} onOpen={openSpace} onOpenSources={(id) => openSpace(id, "sources")} />;

  return (
    <AppShell
      current={nav} user={currentUser} onNavigate={navigate}
      onLogout={() => logout().finally(() => setCurrentUser(null))}
    >
      {page}
    </AppShell>
  );
}
