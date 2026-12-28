import { useCallback, useEffect, useState } from "react";
import { askQuestionStream, listDocuments, summarizeDocument } from "./api";
import Chat from "./components/Chat";
import DocumentList from "./components/DocumentList";
import UploadPanel from "./components/UploadPanel";
import "./App.css";

const REPO_URL = "https://github.com/akshats1/docassist";
const NOT_FOUND = "I couldn't find this in the uploaded documents."; // the backend's fixed refusal sentence

/** Very short or "explain it"-style questions can't be answered by search; for those we point to Summarize. */
function isVague(question) {
  return question.trim().split(/\s+/).length <= 3 || /\b(explain|summari[sz]e|summary|overview)\b/i.test(question);
}

/**
 * Owns the shared state — the documents and the conversation — and passes it down, like a main window owning
 * the model. The document list (Summarize buttons) and the chat both add to the same conversation.
 */
export default function App() {
  const [documents, setDocuments] = useState([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState(null);
  const [messages, setMessages] = useState([]); // [{role, text?, sources?, notFound?, vague?, error?, summary?}]
  const [busy, setBusy] = useState(null); // null, or what we're doing, e.g. "Searching your documents…"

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

  /** Show the request in the chat, call the API, then show the reply (or the error). One at a time. */
  async function run(request, busyText, call) {
    if (busy) return;
    setMessages((m) => [...m, { role: "user", text: request }]);
    setBusy(busyText);
    try {
      const reply = await call();
      setMessages((m) => [...m, reply]);
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", text: err.message, error: true }]);
    } finally {
      setBusy(null);
    }
  }

  /** Stream the answer: the reply grows word by word, then gets its citations when the model is done. */
  async function ask(question) {
    if (busy) return;
    setMessages((m) => [...m, { role: "user", text: question }]);
    setBusy("Searching your documents…");
    let started = false; // has the first word arrived?
    const replaceLast = (msg) => setMessages((m) => (started ? [...m.slice(0, -1), msg] : [...m, msg]));
    try {
      const { answer, sources, found } = await askQuestionStream(question, (text) => {
        if (!started) {
          started = true;
          setMessages((m) => [...m, { role: "assistant", text, streaming: true }]);
        } else {
          setMessages((m) => [...m.slice(0, -1), { ...m[m.length - 1], text: m[m.length - 1].text + text }]);
        }
      });
      const notFound = found === false || answer.trim() === NOT_FOUND; // older servers don't send `found`
      replaceLast({ role: "assistant", text: answer, sources, notFound, vague: notFound && isVague(question) });
    } catch (err) {
      replaceLast({ role: "assistant", text: err.message, error: true });
    } finally {
      setBusy(null);
    }
  }

  const summarize = (id) =>
    run(`Summarize ${id}`, `Reading all of ${id}…`, async () => ({
      role: "assistant",
      summary: await summarizeDocument(id),
    }));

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
          <DocumentList
            documents={documents}
            loaded={loaded}
            busy={Boolean(busy)}
            onDeleted={refresh}
            onSummarize={summarize}
          />
        </aside>
        <Chat
          documents={documents}
          messages={messages}
          busy={busy}
          onAsk={ask}
          onSummarize={summarize}
          onClear={() => setMessages([])}
        />
      </main>

      <footer className="footer">
        Answers come only from the uploaded PDFs — if they don't contain the answer, DocAssist says so. This demo
        runs on a free AI tier: please upload public documents only.
      </footer>
    </div>
  );
}
