from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    document_id: str
    text: str
    chunk_index: int
    metadata: dict[str, str | int | float] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    retrieval_scores: list[float]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int


class EvalQuestion(BaseModel):
    question: str
    relevant_chunk_ids: list[str]
    ground_truth_answer: str | None = None


class EvalDataset(BaseModel):
    name: str
    questions: list[EvalQuestion]


class MetricResult(BaseModel):
    name: str
    value: float
    details: dict[str, float | int | str] = Field(default_factory=dict)


class EvalReport(BaseModel):
    dataset_name: str
    metrics: list[MetricResult]
    per_question: list[dict[str, float | int | str | list[str]]]
