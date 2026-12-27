import { useEffect, useRef, useState } from "react";
import { MAX_UPLOAD_MB, uploadDocument } from "../api";

/** Drag-and-drop (or click) a PDF; shows progress, then tells the parent to refresh the document list. */
export default function UploadPanel({ onUploaded }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(null); // name of the file being indexed
  const [message, setMessage] = useState(null); // {kind: "ok" | "error", text}

  useEffect(() => {
    // A file dropped outside the drop zone would make the browser open the PDF and lose the chat
    const block = (e) => e.preventDefault();
    window.addEventListener("dragover", block);
    window.addEventListener("drop", block);
    return () => {
      window.removeEventListener("dragover", block);
      window.removeEventListener("drop", block);
    };
  }, []);

  async function upload(file) {
    if (!file || busy) return;
    // Quick checks in the browser save a pointless upload; the API checks again (never trust the client)
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setMessage({ kind: "error", text: "Please choose a PDF file." });
      return;
    }
    if (file.size > MAX_UPLOAD_MB * 2 ** 20) {
      setMessage({ kind: "error", text: `That file is larger than ${MAX_UPLOAD_MB} MB.` });
      return;
    }
    setBusy(file.name);
    setMessage(null);
    try {
      const result = await uploadDocument(file);
      setMessage({ kind: "ok", text: `Ready: ${result.id} — ${result.pages_with_text} pages, ${result.chunks} chunks` });
      await onUploaded();
    } catch (err) {
      setMessage({ kind: "error", text: err.message });
    } finally {
      setBusy(null);
      if (inputRef.current) inputRef.current.value = ""; // allow picking the same file again
    }
  }

  function openPicker() {
    if (!busy) inputRef.current?.click();
  }

  return (
    <section className="panel">
      <h2>Add a PDF</h2>
      <div
        className={`dropzone${dragging ? " dragging" : ""}${busy ? " busy" : ""}`}
        role="button"
        tabIndex={0}
        aria-disabled={Boolean(busy)}
        onClick={openPicker}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openPicker();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(e) => {
          // dragleave also fires when moving onto the text inside the zone; only reset when really leaving
          if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          upload(e.dataTransfer.files[0]);
        }}
      >
        {busy ? (
          <>
            <span className="spinner" aria-hidden="true" />
            <span>
              Reading and indexing <b>{busy}</b>…
            </span>
          </>
        ) : (
          <>
            <span className="drop-icon" aria-hidden="true">
              ⇪
            </span>
            <span>
              <b>Drop a PDF</b> or click to browse
            </span>
            <span className="hint">Text PDFs, not scans · max {MAX_UPLOAD_MB} MB</span>
          </>
        )}
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf,.pdf"
        hidden
        onChange={(e) => upload(e.target.files[0])}
      />
      {message && (
        <p className={`notice ${message.kind}`} role="status">
          {message.text}
        </p>
      )}
    </section>
  );
}
