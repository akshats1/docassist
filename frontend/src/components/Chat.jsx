import { useState } from "react";
import { askQuestion, documentPageUrl } from "../api";

/** Ask questions; show answers with sources that open the PDF at the cited page. */
export default function Chat({ disabled }) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]); // [{role: "user"|"assistant", text, sources?, error?}]
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault(); // stop the browser reloading the page on form submit
    const q = question.trim();
    if (q.length < 3 || busy) return;
    setMessages((m) => [...m, { role: "user", text: q }]);
    setQuestion("");
    setBusy(true);
    try {
      const { answer, sources } = await askQuestion(q);
      setMessages((m) => [...m, { role: "assistant", text: answer, sources }]);
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", text: err.message, error: true }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel chat">
      <h2>Ask a question</h2>
      <div className="messages">
        {messages.length === 0 && <p className="muted">Answers come only from your documents, with page sources.</p>}
        {messages.map((msg, i) => (
          <div key={i} className={`msg ${msg.role}${msg.error ? " error" : ""}`}>
            <p>{msg.text}</p>
            {msg.sources?.length > 0 && (
              <ul className="sources">
                {msg.sources.map((s) => (
                  <li key={`${s.document}-${s.page}`}>
                    <a href={documentPageUrl(s.document, s.page)} target="_blank" rel="noreferrer" title={s.snippet}>
                      {s.document}, page {s.page}
                    </a>
                    <span className="snippet">“{s.snippet}”</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ))}
        {busy && <p className="muted">Thinking…</p>}
      </div>
      <form onSubmit={handleSubmit}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={disabled ? "Upload a PDF first" : "e.g. What happens to rejected lots?"}
          maxLength={1000}
          disabled={disabled}
        />
        <button type="submit" disabled={disabled || busy || question.trim().length < 3}>
          Ask
        </button>
      </form>
    </section>
  );
}
