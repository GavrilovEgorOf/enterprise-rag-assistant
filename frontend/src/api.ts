const API = "/api/v1";

export interface DocumentInfo {
  document_id: string;
  filename: string;
  chunk_count: number;
}

export interface Citation {
  chunk_id: string;
  document_id: string;
  text: string;
  score: number;
}

export interface RAGResponse {
  question: string;
  answer: string;
  citations: Citation[];
  retrieval_scores: number[];
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch(`${API}/documents`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function uploadDocument(file: File): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/documents/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function askQuestion(question: string): Promise<RAGResponse> {
  const res = await fetch(`${API}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(`${API}/documents/${documentId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
}
