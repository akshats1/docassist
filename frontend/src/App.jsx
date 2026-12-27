import { useCallback, useEffect, useState } from "react";
import { listDocuments } from "./api";
import Chat from "./components/Chat";
import DocumentList from "./components/DocumentList";
import UploadPanel from "./components/UploadPanel";
import "./App.css";

/** Owns the shared state (the document list) and passes it down, like a main window owning the model. */
export default function App() {
  const [documents, setDocuments] = useState([]);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refresh(); // load the list once when the page opens
  }, [refresh]);

  return (
    <div className="app">
      <header>
        <h1>DocAssist</h1>
        <p className="muted">Ask questions about your PDFs — answers cite the pages they come from.</p>
      </header>
      {error && <p className="error banner">{error}</p>}
      <div className="layout">
        <aside>
          <UploadPanel onUploaded={refresh} />
          <DocumentList documents={documents} onDeleted={refresh} />
        </aside>
        <Chat disabled={documents.length === 0} />
      </div>
    </div>
  );
}
