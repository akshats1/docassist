// All calls to the DocAssist API live here; components never call fetch() directly.
// VITE_API_URL comes from frontend/.env (baked in at build time — never put secrets there).
export const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000/api/v1";
export const MAX_UPLOAD_MB = 10; // checked in the browser for quick feedback; the API enforces it too

/** fetch() + our error shape: non-2xx responses become an Error carrying the API's "detail" text. */
async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`${API_URL}${path}`, options);
  } catch {
    throw new Error("Can't reach DocAssist right now. Check your connection and try again.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  return res.status === 204 ? null : res.json();
}

/** GET /documents -> [{id, chunks}] */
export async function listDocuments() {
  const data = await request("/documents");
  return data.documents;
}

/** POST /documents (multipart form, like curl -F file=@x.pdf) -> {id, chunks, pages_with_text} */
export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/documents", { method: "POST", body: form }); // browser sets the multipart header
}

/** DELETE /documents/{id} */
export function deleteDocument(id) {
  return request(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
}

/** POST /chat -> {answer, sources: [{document, page, snippet}]} */
export function askQuestion(question) {
  return request("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

/**
 * POST /chat/stream (Server-Sent Events): calls onToken(text) as the answer is written,
 * then resolves with the final {answer, sources} (citations are only known at the end).
 */
export async function askQuestionStream(question, onToken) {
  let res;
  try {
    res = await fetch(`${API_URL}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
  } catch {
    throw new Error("Can't reach DocAssist right now. Check your connection and try again.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      // one event = "event: <name>\ndata: <json>" followed by a blank line
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] ?? "{}");
      if (event === "token") onToken(data.text);
      else if (event === "error") throw new Error(data.detail);
      else if (event === "done") return data;
    }
  }
  throw new Error("The answer was cut off. Please try again.");
}

/** POST /documents/{id}/summary -> {document, overview, key_points: [{point, page}], pages_summarized, truncated} */
export function summarizeDocument(id) {
  return request(`/documents/${encodeURIComponent(id)}/summary`, { method: "POST" });
}

/** URL that opens the stored PDF at a page in the browser's built-in viewer. */
export function documentPageUrl(id, page) {
  return `${API_URL}/documents/${encodeURIComponent(id)}/file#page=${page}`;
}
