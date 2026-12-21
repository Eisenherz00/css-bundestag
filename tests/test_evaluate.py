"""Tests for the within-debate AUC in scripts/04_evaluate.py."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "evaluate", Path(__file__).resolve().parents[1] / "scripts" / "04_evaluate.py"
)
evaluate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(evaluate)  # type: ignore[union-attr]  # spec of an existing file


def _debate(
    gov_scores: list[float], opp_scores: list[float], debate_id: str = "d1"
) -> pd.DataFrame:
    """Builds the scores of one debate."""
    return pd.DataFrame(
        {
            "debate_id": debate_id,
            "period": "P1",
            "gov": [1] * len(gov_scores) + [0] * len(opp_scores),
            "score": gov_scores + opp_scores,
        }
    )


@pytest.mark.parametrize(
    ("gov_scores", "opp_scores", "expected"),
    [
        ([0.45, 0.70, 0.85], [0.20, 0.55], 5 / 6),
        ([0.9], [0.1], 1.0),
        ([0.1], [0.9], 0.0),
        ([0.5], [0.5], 0.5),
    ],
    ids=["five-of-six-pairs", "perfect", "reversed", "tie-counts-half"],
)
def test_debate_auc_counts_pairs_won_by_government(
    gov_scores: list[float], opp_scores: list[float], expected: float
) -> None:
    """Gives the share of government-opposition pairs the government speech wins."""
    da = evaluate.debate_auc(_debate(gov_scores, opp_scores))

    assert da.auc.iloc[0] == pytest.approx(expected)


def test_debate_auc_skips_debate_with_one_side_only() -> None:
    """Leaves out a debate without an opposition speech."""
    sc = pd.concat([_debate([0.9], [0.1]), _debate([0.4, 0.6], [], debate_id="d2")])

    da = evaluate.debate_auc(sc)

    assert da.debate_id.tolist() == ["d1"]
