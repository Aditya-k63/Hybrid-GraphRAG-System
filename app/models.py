from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    session_id: str | None = None
    use_graph: bool = True
    mode: str = "hybrid"
    ground_truth: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    chunks_used: int
    retrieval_type: str
    sources: list[str]
    verified: bool | None = None
    confidence: float | None = None
    mode: str | None = None
    used_web_fallback: bool | None = None
    crag_grade: str | None = None


class UploadResponse(BaseModel):
    filename: str
    chunks_inserted: int
    entities_extracted: int
    relationships_found: int
    message: str


class EvaluatedQueryResponse(BaseModel):
    question: str
    answer: str
    chunks_used: int
    retrieval_type: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    overall_score: float
    # Optional extras: populated by /evaluate-query so eval harnesses can
    # compute retrieval metrics and reference-based RAGAS scores.
    contexts: list[str] | None = None
    sources: list[str] | None = None
    context_recall: float | None = None
    factual_correctness: float | None = None


class DocumentInfo(BaseModel):
    filename: str
    chunks: int
    entities: int
    uploaded_at: str | None


class HealthResponse(BaseModel):
    status: str
    postgres: str
    neo4j: str
    cache_size: int
