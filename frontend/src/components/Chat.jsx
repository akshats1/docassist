import { useEffect, useRef, useState } from "react";
import { documentPageUrl } from "../api";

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
            title={s.score != null ? `Open the PDF at this page · ${Math.round(s.score * 100)}% match` : "Open the PDF at this page"}
          >
            📄 {s.document} · p.{s.page}
          </a>
        ))}
      </div>
      <details>
        <summary>Show quotes ({sources.length})</summary>
        {sources.map((s) => (
          <blockquote key={`${s.document}-${s.page}`}>
            <span className="quote-ref">p.{s.page}</span>
            {s.score != null && (
              <span className="score" title="How similar this passage is to your question (cosine similarity)">
                {Math.round(s.score * 100)}% match
              </span>
            )}{" "}
            {s.snippet}
          </blockquote>
        ))}
      </details>
    </div>
  );
}

/** A whole-document summary: overview, then key points that each link to their page. */
function Summary({ summary }) {
  const { document, overview, key_points: points, pages_summarized: pages, truncated } = summary;
  return (
    <>
      <span className="summary-label">Summary · {document}</span>
      <p>{overview}</p>
      {points.length > 0 && (
        <ul className="key-points">
          {points.map((kp, i) => (
            <li key={i}>
              {kp.point}{" "}
              <a
                className="chip page-chip"
                href={documentPageUrl(document, kp.page)}
                target="_blank"
                rel="noreferrer"
                title="Open the PDF at this page"
              >
                p.{kp.page}
              </a>
            </li>
          ))}
        </ul>
      )}
      {truncated && <p className="tip">Long document: this summary covers the first {pages} pages.</p>}
    </>
  );
}

/** The conversation (owned by App) plus the question box. */
export default function Chat({ documents, messages, busy, onAsk, onSummarize, onClear }) {
  const [question, setQuestion] = useState("");
  const inputRef = useRef(null);
  const endRef = useRef(null);
  const wasBusy = useRef(false);
  const disabled = documents.length === 0;
  const hasSample = documents.some((d) => d.id === SAMPLE);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); // keep the newest message in view
  }, [messages, busy]);

  useEffect(() => {
    // When a reply arrives: ready for the next question on desktop; on phones focusing would pop the keyboard up
    if (wasBusy.current && !busy && !window.matchMedia("(pointer: coarse)").matches) inputRef.current?.focus();
    wasBusy.current = Boolean(busy);
  }, [busy]);

  function submit(e) {
    e.preventDefault(); // stop the browser reloading the page on submit
    const q = question.trim();
    if (q.length < 3 || busy || disabled) return;
    setQuestion("");
    onAsk(q);
  }

  return (
    <section className="panel chat" aria-label="Chat">
      <div className="chat-header">
        <h2>Ask a question</h2>
        {messages.length > 0 && (
          <button className="link-btn" onClick={onClear} disabled={Boolean(busy)}>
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
                <p className="muted">
                  Answers come only from your PDFs — with the pages they came from. For an overview, press
                  “Summarize” next to a document.
                </p>
                {hasSample && (
                  <div className="suggestions">
                    <button className="suggestion primary" onClick={() => onSummarize(SAMPLE)}>
                      ✨ Summarize the sample manual
                    </button>
                    <span className="muted small">or ask it:</span>
                    {SAMPLE_QUESTIONS.map((q) => (
                      <button key={q} className="suggestion" onClick={() => onAsk(q)}>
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
            className={`msg ${msg.role}${msg.error ? " error" : ""}${msg.notFound ? " not-found" : ""}${
              msg.summary ? " summary" : ""
            }`}
          >
            {msg.summary ? (
              <Summary summary={msg.summary} />
            ) : (
              <>
                {msg.notFound && <span className="not-found-label">Not in your documents</span>}
                <p>
                  {msg.text}
                  {msg.streaming && <span className="cursor" aria-hidden="true" />}
                </p>
                {msg.notFound && (
                  <p className="tip">
                    {msg.vague
                      ? "Want an overview? Press “Summarize” next to a document. For a question, name the topic — e.g. “What were the test results?”"
                      : "Tip: rephrase the question, or check that the right PDF is uploaded."}
                  </p>
                )}
                {msg.sources?.length > 0 && <Sources sources={msg.sources} />}
              </>
            )}
          </div>
        ))}

        {busy && !messages.at(-1)?.streaming && (
          <div className="msg thinking" role="status">
            <span className="dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            {busy}
          </div>
        )}
        <div ref={endRef} />
      </div>

      <form className="composer" onSubmit={submit}>
        <input
          ref={inputRef}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={disabled ? "Add a PDF first" : "Ask about your PDFs…"}
          maxLength={1000}
          disabled={disabled}
          aria-label="Your question"
        />
        <button type="submit" disabled={disabled || Boolean(busy) || question.trim().length < 3}>
          Ask
        </button>
      </form>
    </section>
  );
}
