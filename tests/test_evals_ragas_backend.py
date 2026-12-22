"""Offline tests for the version-adaptive RAGAS backend (no LLM calls)."""
from app.evaluation import ragas as backend


class _Column:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _Frame:
    def __init__(self, data):
        self._data = data

    @property
    def columns(self):
        return list(self._data)

    def __getitem__(self, name):
        return _Column(self._data[name])

    @property
    def empty(self):
        return not self._data


def test_ragas_version_is_a_tuple():
    version = backend.ragas_version()
    assert isinstance(version, tuple) and len(version) == 2


def test_normalize_frame_maps_metric_aliases():
    frame = _Frame(
        {
            "faithfulness": [0.8, 0.6],
            "answer_relevancy": [0.5, float("nan")],
            "llm_context_precision_without_reference": [0.4],
            "some_other_column": [1.0],
        }
    )
    scores = backend._normalize_frame(frame)
    assert scores["faithfulness"] == 0.7
    assert scores["answer_relevance"] == 0.5  # NaN dropped
    assert scores["context_precision"] == 0.4
    assert "some_other_column" not in scores


def test_to_scores_keeps_backward_compatible_keys():
    scores = backend._to_scores(
        {
            "faithfulness": 0.8,
            "answer_relevance": 0.6,
            "context_precision": 0.5,
            "context_recall": 0.7,
            "factual_correctness": 0.6,
        }
    )
    assert {"faithfulness", "answer_relevance", "context_precision", "overall_score"} <= set(scores)
    assert scores["overall_score"] == round(0.8 * 0.4 + 0.6 * 0.4 + 0.5 * 0.2, 4)
    assert scores["context_recall"] == 0.7
    assert scores["factual_correctness"] == 0.6


def test_to_scores_omits_reference_metrics_without_ground_truth():
    scores = backend._to_scores({"faithfulness": 0.5, "answer_relevance": 0.5, "context_precision": 0.5})
    assert "context_recall" not in scores
    assert "factual_correctness" not in scores


def test_semantic_similarity_evaluate_handles_empty_inputs():
    result = backend.semantic_similarity_evaluate("", "", [])
    assert result["overall_score"] == 0.0
