import { useCallback, useEffect, useState } from "react";
import { listDocuments } from "./api";
import Chat from "./components/Chat";
import DocumentList from "./components/DocumentList";
import UploadPanel from "./components/UploadPanel";
import "./App.css";

const REPO_URL = "https://github.com/akshats1/docassist";

/** Owns the shared state (the document list) and passes it down, like a main window owning the model. */
export default function App() {
  const [documents, setDocuments] = useState([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setError(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    refresh(); // load the list once when the page opens
  }, [refresh]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">
            📄
          </span>
          <div>
            <h1>DocAssist</h1>
            <p className="tagline">Ask your PDFs. Every answer shows the page it came from.</p>
          </div>
        </div>
        <a className="source-link" href={REPO_URL} target="_blank" rel="noreferrer">
          Source on GitHub ↗
        </a>
      </header>

      {error && (
        <p className="banner" role="alert">
          {error}
        </p>
      )}

      <main className="layout">
        <aside className="sidebar">
          <UploadPanel onUploaded={refresh} />
          <DocumentList documents={documents} loaded={loaded} onDeleted={refresh} />
        </aside>
        <Chat documents={documents} />
      </main>

      <footer className="footer">
        Answers come only from the uploaded PDFs — if they don't contain the answer, DocAssist says so. This demo
        runs on a free AI tier: please upload public documents only.
      </footer>
    </div>
  );
}
