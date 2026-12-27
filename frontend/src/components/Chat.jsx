import { useEffect, useRef, useState } from "react";
import { askQuestion, documentPageUrl } from "../api";

const NOT_FOUND = "I couldn't find this in the uploaded documents."; // the backend's fixed refusal sentence
const SAMPLE = "sample_qc_manual.pdf";
const SAMPLE_QUESTIONS = [
  "What happens to rejected lots?",
  "How quickly must a supplier send a containment plan?",
  "When is a supplier put on probation?",
];

/** Page chips that open the PDF at the cited page; the quotes stay folded until asked for. */
function Sources({ sources }) {
  return (
    <div className="sources">
      <div className="chips">
        {sources.map((s) => (
          <a
            key={`${s.document}-${s.page}`}
            className="chip"
            href={documentPageUrl(s.document, s.page)}
            target="_blank"
            rel="noreferrer"
            title="Open the PDF at this page"
          >
            📄 {s.document} · p.{s.page}
          </a>
        ))}
      </div>
      <details>
        <summary>Show quotes ({sources.length})</summary>
        {sources.map((s) => (
          <blockquote key={`${s.document}-${s.page}`}>
            <span className="quote-ref">p.{s.page}</span> {s.snippet}
          </blockquote>
        ))}
      </details>
    </div>
  );
}

/** Ask questions; answers come with page sources. */
export default function Chat({ documents }) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]); // [{role, text, sources?, notFound?, error?}]
  const [busy, setBusy] = useState(false);
  const inputRef = useRef(null);
  const endRef = useRef(null);
  const disabled = documents.length === 0;
  const hasSample = documents.some((d) => d.id === SAMPLE);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); // keep the newest message in view
  }, [messages, busy]);

  async function send(text) {
    const q = text.trim();
    if (q.length < 3 || busy || disabled) return;
    setMessages((m) => [...m, { role: "user", text: q }]);
    setQuestion("");
    setBusy(true);
    try {
      const { answer, sources } = await askQuestion(q);
      setMessages((m) => [...m, { role: "assistant", text: answer, sources, notFound: answer.trim() === NOT_FOUND }]);
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", text: err.message, error: true }]);
    } finally {
      setBusy(false);
      // Ready for the next question on desktop; on phones focusing would pop the keyboard up over the answer
      if (!window.matchMedia("(pointer: coarse)").matches) inputRef.current?.focus();
    }
  }

  return (
    <section className="panel chat" aria-label="Chat">
      <div className="chat-header">
        <h2>Ask a question</h2>
        {messages.length > 0 && (
          <button className="link-btn" onClick={() => setMessages([])} disabled={busy}>
            Clear chat
          </button>
        )}
      </div>

      <div className="messages" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty">
            {disabled ? (
              <p className="muted">Add a PDF on the left, then ask anything about it.</p>
            ) : (
              <>
                <p className="empty-title">Ask anything about your documents</p>
                <p className="muted">Answers come only from your PDFs — with the pages they came from.</p>
                {hasSample && (
                  <div className="suggestions">
                    <span className="muted small">Try the sample manual:</span>
                    {SAMPLE_QUESTIONS.map((q) => (
                      <button key={q} className="suggestion" onClick={() => send(q)}>
                        {q}
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {messages.map((msg, i) => (
          <div
            key={i}
            className={`msg ${msg.role}${msg.error ? " error" : ""}${msg.notFound ? " not-found" : ""}`}
          >
            {msg.notFound && <span className="not-found-label">Not in your documents</span>}
            <p>{msg.text}</p>
            {msg.notFound && <p className="tip">Tip: rephrase the question, or check that the right PDF is uploaded.</p>}
            {msg.sources?.length > 0 && <Sources sources={msg.sources} />}
          </div>
        ))}

        {busy && (
          <div className="msg thinking" role="status">
            <span className="dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            Searching your documents…
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault(); // stop the browser reloading the page on submit
          send(question);
        }}
      >
        <input
          ref={inputRef}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={disabled ? "Add a PDF first" : "Ask about your PDFs…"}
          maxLength={1000}
          disabled={disabled}
          aria-label="Your question"
        />
        <button type="submit" disabled={disabled || busy || question.trim().length < 3}>
          Ask
        </button>
      </form>
    </section>
  );
}
