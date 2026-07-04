import { useCallback, useEffect, useState } from "react";
import {
  askQuestion,
  deleteDocument,
  listDocuments,
  uploadDocument,
  type DocumentInfo,
  type RAGResponse,
} from "./api";

export default function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [question, setQuestion] = useState("");
  const [response, setResponse] = useState<RAGResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load documents");
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setLoading(true);
    try {
      await uploadDocument(file);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setLoading(false);
      e.target.value = "";
    }
  }

  async function onAsk(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setError(null);
    setLoading(true);
    try {
      setResponse(await askQuestion(question.trim()));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ask failed");
    } finally {
      setLoading(false);
    }
  }

  async function onDelete(id: string) {
    setLoading(true);
    try {
      await deleteDocument(id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="layout">
      <header>
        <h1>RAG Eval Platform</h1>
        <p>Upload documents, ask questions, inspect citations.</p>
      </header>

      {error && <div className="error">{error}</div>}

      <section className="card">
        <h2>Documents</h2>
        <label className="upload-btn">
          Upload PDF / TXT / MD
          <input type="file" accept=".pdf,.txt,.md" onChange={onUpload} hidden />
        </label>
        <ul className="doc-list">
          {documents.length === 0 && <li className="muted">No documents indexed yet.</li>}
          {documents.map((d) => (
            <li key={d.document_id}>
              <span>
                {d.filename} <small>({d.chunk_count} chunks)</small>
              </span>
              <button type="button" onClick={() => onDelete(d.document_id)} disabled={loading}>
                Delete
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section className="card">
        <h2>Ask</h2>
        <form onSubmit={onAsk} className="ask-form">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="What is precision@k used for?"
            disabled={loading}
          />
          <button type="submit" disabled={loading || !question.trim()}>
            {loading ? "..." : "Ask"}
          </button>
        </form>

        {response && (
          <div className="answer">
            <h3>Answer</h3>
            <p>{response.answer}</p>
            <h3>Citations ({response.citations.length})</h3>
            <ol>
              {response.citations.map((c, i) => (
                <li key={c.chunk_id}>
                  <div className="citation-meta">
                    [{i + 1}] score={c.score.toFixed(3)} · {c.chunk_id.slice(0, 24)}…
                  </div>
                  <blockquote>{c.text}</blockquote>
                </li>
              ))}
            </ol>
          </div>
        )}
      </section>
    </div>
  );
}
