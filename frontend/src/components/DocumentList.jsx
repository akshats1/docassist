import { useState } from "react";
import { deleteDocument } from "../api";

/** The indexed documents, from GET /documents, each with a Delete button. */
export default function DocumentList({ documents, onDeleted }) {
  const [deleting, setDeleting] = useState(null); // id being deleted: disables its button (no double delete)

  async function handleDelete(id) {
    if (!confirm(`Delete ${id}? Its chunks and the stored file will be removed.`)) return;
    setDeleting(id);
    try {
      await deleteDocument(id);
      await onDeleted(); // the parent owns the list, so it re-fetches it
    } catch (err) {
      alert(err.message); // the API's "detail", e.g. "Document 'x.pdf' not found"
    } finally {
      setDeleting(null);
    }
  }

  if (documents.length === 0) {
    return (
      <section className="panel">
        <h2>Documents</h2>
        <p className="muted">No documents yet — upload a PDF to start.</p>
      </section>
    );
  }

  return (
    <section className="panel">
      <h2>Documents</h2>
      <ul className="doc-list">
        {documents.map((doc) => (
          <li key={doc.id}>
            <span className="doc-name">{doc.id}</span>
            <span className="muted">{doc.chunks} chunks</span>
            <button className="danger" onClick={() => handleDelete(doc.id)} disabled={deleting === doc.id}>
              {deleting === doc.id ? "Deleting…" : "Delete"}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
