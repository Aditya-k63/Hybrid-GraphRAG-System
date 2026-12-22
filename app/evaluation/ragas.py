import logging
from typing import Any

logger = logging.getLogger(__name__)

RAGAS_AVAILABLE = False
_datasets_available = False

try:
    import ragas  # noqa: F401
    RAGAS_AVAILABLE = True
except Exception as e:  # noqa: BLE001 - any import failure means "fall back"
    logger.warning(f"ragas metrics unavailable: {e}. Using semantic similarity fallback")

try:
    from datasets import Dataset
    _datasets_available = True
except ImportError:
    logger.warning("datasets not installed. Install with: pip install datasets")

# RAGAS column/metric name -> key used by this project.
_METRIC_ALIASES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevance",
    "answer_relevance": "answer_relevance",
    "context_precision": "context_precision",
    "llm_context_precision_without_reference": "context_precision",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
    "answer_correctness": "answer_correctness",
    "factual_correctness": "factual_correctness",
}


def ragas_version() -> tuple[int, ...]:
    """RAGAS major/minor version without importing the package."""
    try:
        from importlib.metadata import version

        parts = version("ragas").split(".")[:2]
    except Exception:  # noqa: BLE001
        return (0, 0)
    numbers = []
    for part in parts:
        digits = "".join(ch for ch in part if ch.isdigit())
        numbers.append(int(digits) if digits else 0)
    return tuple(numbers) or (0, 0)


def _get_llm_for_ragas():
    """Get a LangChain-compatible LLM for RAGAS evaluation using Groq."""
    try:
        from langchain_groq import ChatGroq
        from app.config import settings
        return ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model=settings.LLM_MODEL,
            temperature=0.0,
            max_tokens=1024,
        )
    except ImportError:
        logger.error("langchain-groq not installed for RAGAS")
        return None
    except Exception as e:
        logger.error(f"Failed to create RAGAS LLM: {e}")
        return None


def _get_embeddings_for_ragas():
    """LangChain-compatible embeddings backed by the app's embedding model."""
    try:
        from langchain_core.embeddings import Embeddings
        from app.ingestion.embedder import get_embedder
    except ImportError as e:
        logger.warning(f"Embeddings unavailable for RAGAS: {e}")
        return None

    class _AppEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float(x) for x in vec] for vec in get_embedder().encode(list(texts))]

        def embed_query(self, text: str) -> list[float]:
            return [float(x) for x in get_embedder().encode(text)]

    return _AppEmbeddings()


def _fallback_evaluate(question: str, answer: str, contexts: list[str]) -> dict:
    """Backward-compatible name for the semantic-similarity fallback evaluator.

    This is a heuristic proxy and is NOT equivalent to RAGAS faithfulness.
    """
    return semantic_similarity_evaluate(question, answer, contexts)


def _extract_result_row(result: Any) -> dict:
    """Normalize RAGAS result objects across supported RAGAS releases."""
    if isinstance(result, dict):
        return result
    try:
        if hasattr(result, "to_pandas"):
            frame = result.to_pandas()
            if not frame.empty:
                return frame.iloc[0].to_dict()
    except Exception:
        pass
    try:
        return result[0]
    except Exception:
        return {}


def _normalize_frame(frame) -> dict[str, float]:
    """Map a RAGAS result dataframe to canonical metric name -> mean score."""
    buckets: dict[str, list[float]] = {}
    for column in frame.columns:
        raw_name = str(column).split("[")[0].strip().lower()
        canonical = _METRIC_ALIASES.get(raw_name)
        if canonical is None:
            continue
        for value in frame[column].tolist():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number == number:  # drop NaN
                buckets.setdefault(canonical, []).append(number)
    return {
        name: round(sum(values) / len(values), 4)
        for name, values in buckets.items()
        if values
    }


def _evaluate_collections(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    llm,
    embeddings,
) -> dict[str, float]:
    """RAGAS >= 0.4 collections API."""
    from ragas import EvaluationDataset, evaluate as ragas_evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=contexts or None,
        response=answer,
        reference=ground_truth or None,
    )
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()]
    if ground_truth:
        metrics.extend([LLMContextRecall(), FactualCorrectness()])

    result = ragas_evaluate(
        dataset=EvaluationDataset(samples=[sample]),
        metrics=metrics,
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        show_progress=False,
        raise_exceptions=False,
    )
    return _normalize_frame(result.to_pandas())


def _evaluate_legacy(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    llm,
    embeddings,
) -> dict[str, float]:
    """RAGAS 0.2 / 0.3 legacy dataset API."""
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    data = {"question": [question], "answer": [answer], "contexts": [contexts]}
    metrics = [faithfulness, answer_relevancy, context_precision]
    if ground_truth:
        data["ground_truth"] = [ground_truth]
        metrics.extend([context_recall, answer_correctness])

    result = ragas_evaluate(
        Dataset.from_dict(data),
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )
    return _normalize_frame(result.to_pandas())


def _to_scores(raw: dict[str, float]) -> dict:
    """Project raw RAGAS scores onto the keys the API has always returned."""
    faithfulness = raw.get("faithfulness", 0.0)
    relevance = raw.get("answer_relevance", 0.0)
    precision = raw.get("context_precision", 0.0)
    scores = {
        "faithfulness": faithfulness,
        "answer_relevance": relevance,
        "context_precision": precision,
        "overall_score": round(
            faithfulness * 0.4 + relevance * 0.4 + precision * 0.2, 4
        ),
    }
    for key in ("context_recall", "factual_correctness", "answer_correctness"):
        if key in raw:
            scores[key] = raw[key]
    return scores


def evaluate(
    question: str, answer: str, contexts: list[str], ground_truth: str = ""
) -> dict:
    """Evaluate answer quality using RAGAS, with a semantic-similarity fallback."""
    from app.config import settings

    if not settings.ENABLE_LIVE_LLM:
        return _fallback_evaluate(question, answer, contexts)

    if not RAGAS_AVAILABLE:
        return _fallback_evaluate(question, answer, contexts)

    if not _datasets_available:
        logger.warning("datasets not installed, using semantic similarity fallback")
        return _fallback_evaluate(question, answer, contexts)

    llm = _get_llm_for_ragas()
    if llm is None:
        logger.warning("LLM not available for RAGAS, using semantic similarity fallback")
        return _fallback_evaluate(question, answer, contexts)

    embeddings = _get_embeddings_for_ragas()
    if embeddings is None:
        logger.warning("Embeddings not available for RAGAS, using semantic similarity fallback")
        return _fallback_evaluate(question, answer, contexts)

    try:
        if ragas_version() >= (0, 4):
            raw = _evaluate_collections(
                question, answer, contexts, ground_truth, llm, embeddings
            )
        else:
            raw = _evaluate_legacy(
                question, answer, contexts, ground_truth, llm, embeddings
            )
        if not raw:
            raise ValueError("RAGAS returned no scores")
        return _to_scores(raw)
    except Exception as e:  # noqa: BLE001
        logger.error(f"RAGAS evaluation failed: {e}")
        return _fallback_evaluate(question, answer, contexts)


def evaluate_batch(
    questions: list[str],
    answers: list[str],
    contexts_list: list[list[str]],
    ground_truths: list[str] | None = None,
) -> dict:
    """Evaluate a batch of Q&A pairs using RAGAS."""
    from app.config import settings

    pairs = list(zip(questions, answers, contexts_list))

    if not settings.ENABLE_LIVE_LLM:
        results = [
            _fallback_evaluate(q, a, contexts) for q, a, contexts in pairs
        ]
        if not results:
            return {"error": "no evaluation inputs"}
        return {
            "count": len(results),
            "faithfulness": round(sum(r["faithfulness"] for r in results) / len(results), 4),
            "answer_relevance": round(sum(r["answer_relevance"] for r in results) / len(results), 4),
            "context_precision": round(sum(r["context_precision"] for r in results) / len(results), 4),
            "overall_score": round(sum(r["overall_score"] for r in results) / len(results), 4),
            "per_question": results,
        }

    if not RAGAS_AVAILABLE or not _datasets_available:
        return {"error": "ragas or datasets not installed"}

    llm = _get_llm_for_ragas()
    if llm is None:
        return {"error": "LLM not available"}

    embeddings = _get_embeddings_for_ragas()
    if embeddings is None:
        return {"error": "Embeddings not available"}

    truths = ground_truths or ["" for _ in questions]

    try:
        if ragas_version() >= (0, 4):
            from ragas import EvaluationDataset, evaluate as ragas_evaluate
            from ragas.dataset_schema import SingleTurnSample
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import (
                FactualCorrectness,
                Faithfulness,
                LLMContextPrecisionWithoutReference,
                LLMContextRecall,
                ResponseRelevancy,
            )

            samples = [
                SingleTurnSample(
                    user_input=q,
                    retrieved_contexts=contexts or None,
                    response=a,
                    reference=truth or None,
                )
                for q, a, contexts, truth in zip(questions, answers, contexts_list, truths)
            ]
            has_truth = any(truths)
            metrics = [
                Faithfulness(),
                ResponseRelevancy(),
                LLMContextPrecisionWithoutReference(),
            ]
            if has_truth:
                metrics.extend([LLMContextRecall(), FactualCorrectness()])

            result = ragas_evaluate(
                dataset=EvaluationDataset(samples=samples),
                metrics=metrics,
                llm=LangchainLLMWrapper(llm),
                embeddings=LangchainEmbeddingsWrapper(embeddings),
                show_progress=False,
                raise_exceptions=False,
            )
            frame = result.to_pandas()
        else:
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import (
                answer_correctness,
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            data = {
                "question": questions,
                "answer": answers,
                "contexts": contexts_list,
            }
            metrics = [faithfulness, answer_relevancy, context_precision]
            if any(truths):
                data["ground_truth"] = truths
                metrics.extend([context_recall, answer_correctness])

            result = ragas_evaluate(
                Dataset.from_dict(data),
                metrics=metrics,
                llm=llm,
                embeddings=embeddings,
            )
            frame = result.to_pandas()

        raw = _normalize_frame(frame)
        if not raw:
            raise ValueError("RAGAS returned no evaluation rows")

        per_question = []
        for index, question in enumerate(questions):
            row = {"question": question}
            for name in ("faithfulness", "answer_relevance", "context_precision"):
                values = []
                for column in frame.columns:
                    if _METRIC_ALIASES.get(str(column).split("[")[0].strip().lower()) != name:
                        continue
                    try:
                        value = float(frame[column].iloc[index])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if value == value:
                        values.append(value)
                row[name] = round(values[0], 4) if values else 0.0
            per_question.append(row)

        return {
            "count": len(questions),
            **{name: value for name, value in _to_scores(raw).items()},
            "per_question": per_question,
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"Batch RAGAS evaluation failed: {e}")
        return {"error": str(e)}


def semantic_similarity_evaluate(question: str, answer: str, contexts: list[str]) -> dict:
    """Fallback evaluator using embedding cosine similarity.

    WARNING: This is NOT RAGAS faithfulness. It measures semantic similarity
    between answer and context, which is a proxy heuristic only.
    """
    if not question or not answer or not contexts:
        return {"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0, "overall_score": 0.0}
    try:
        from app.ingestion.embedder import get_embedder
        import numpy as np
        model = get_embedder()

        def cos_sim(a, b):
            a, b = np.array(a), np.array(b)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na == 0 or nb == 0:
                return 0.0
            return float(np.dot(a, b) / (na * nb))

        answer_emb = model.encode(answer)
        context = " ".join(contexts)
        context_emb = model.encode(context)
        answer_context_sim = round(cos_sim(answer_emb, context_emb), 4)
        q_emb = model.encode(question)
        a_emb = model.encode(answer)
        question_answer_sim = round(cos_sim(q_emb, a_emb), 4)

        return {
            "faithfulness": answer_context_sim,
            "answer_relevance": question_answer_sim,
            "context_precision": answer_context_sim,
            "overall_score": round(answer_context_sim * 0.4 + question_answer_sim * 0.4 + answer_context_sim * 0.2, 4),
        }
    except Exception:  # noqa: BLE001
        return {"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0, "overall_score": 0.0}
