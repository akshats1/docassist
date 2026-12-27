import { useState } from "react";
import { deleteDocument, documentPageUrl } from "../api";

/** The indexed documents: name (opens the PDF), Summarize, and Delete (or a badge for protected samples). */
export default function DocumentList({ documents, loaded, busy, onDeleted, onSummarize }) {
  const [deleting, setDeleting] = useState(null); // id being deleted: disables its button (no double delete)

  async function handleDelete(id) {
    if (!confirm(`Delete ${id}? Its chunks and the stored file will be removed.`)) return;
    setDeleting(id);
    try {
      await deleteDocument(id);
      await onDeleted(); // the parent owns the list, so it re-fetches it
    } catch (err) {
      alert(err.message); // the API's "detail", e.g. "... is a protected sample and can't be deleted"
    } finally {
      setDeleting(null);
    }
  }

  return (
    <section className="panel">
      <h2>
        Documents {documents.length > 0 && <span className="count">{documents.length}</span>}
      </h2>
      {!loaded ? (
        <p className="muted">Loading…</p>
      ) : documents.length === 0 ? (
        <p className="muted">No documents yet — add a PDF to start.</p>
      ) : (
        <ul className="doc-list">
          {documents.map((doc) => (
            <li key={doc.id}>
              <a className="doc-name" href={documentPageUrl(doc.id, 1)} target="_blank" rel="noreferrer" title={`Open ${doc.id}`}>
                📄 {doc.id}
              </a>
              <div className="doc-actions">
                <span className="doc-meta">{doc.chunks} chunks</span>
                <button
                  className="icon-btn"
                  onClick={() => onSummarize(doc.id)}
                  disabled={busy}
                  aria-label={`Summarize ${doc.id}`}
                >
                  Summarize
                </button>
                {doc.protected ? (
                  <span className="badge" title="Sample document for the demo: it can't be deleted">
                    sample
                  </span>
                ) : (
                  <button
                    className="icon-btn danger"
                    onClick={() => handleDelete(doc.id)}
                    disabled={deleting === doc.id}
                    aria-label={`Delete ${doc.id}`}
                  >
                    {deleting === doc.id ? "Deleting…" : "Delete"}
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
