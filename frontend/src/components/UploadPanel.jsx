import { useState } from "react";
import { uploadDocument } from "../api";

/** Pick a PDF and upload it; tells the parent to refresh the document list when done. */
export default function UploadPanel({ onUploaded }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null); // {kind: "ok" | "error", text}

  async function handleChange(event) {
    const file = event.target.files[0];
    if (!file) return;
    setBusy(true);
    setMessage(null);
    try {
      const result = await uploadDocument(file);
      setMessage({ kind: "ok", text: `Indexed ${result.id}: ${result.pages_with_text} pages, ${result.chunks} chunks` });
      onUploaded();
    } catch (err) {
      setMessage({ kind: "error", text: err.message }); // the API's "detail", e.g. "File is not a valid PDF"
    } finally {
      setBusy(false);
      event.target.value = ""; // allow picking the same file again
    }
  }

  return (
    <section className="panel">
      <h2>Upload a PDF</h2>
      <input type="file" accept="application/pdf,.pdf" onChange={handleChange} disabled={busy} />
      {busy && <p className="muted">Reading and indexing…</p>}
      {message && <p className={message.kind}>{message.text}</p>}
    </section>
  );
}
