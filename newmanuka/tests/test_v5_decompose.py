"""Synthetic score tables only. No checkpoints, decoder or evaluation cases."""

import json
import sys

import pytest

from benchmarks.v5_decompose import decompose, decompose_row, main, summarize_scores


def _row(uid, a, b, category="topic"):
    # Adding a prompt-specific constant to both options must cancel.
    return dict(id=uid, category=category, aa=-10 + a, ab=-10, ba=-12, bb=-12 + b)


def _probe(uid, lengths=(4, 4)):
    def options(a, b):
        return {"a": {"id": 10, "logp": a}, "b": {"id": 11, "logp": b}}

    return dict(
        id=uid,
        category="topic",
        prefix_ids=[8],
        answer_tokens=dict(zip("ab", lengths, strict=True)),
        branch={"prompt_a": options(-1, -5), "prompt_b": options(-7, -3)},
    )


def _model(name, rows):
    return dict(
        path="never-open/" + name,
        model_sha256=name,
        config_sha256="cfg-" + name,
        tokenizer_sha256="vocabulary",
        loop={"start": 2, "end": 3, "passes": 2},
        read_rank=8,
        rows=rows,
    )


def _write(path, *models, **overrides):
    data = dict(models=models, data_sha256="cases", retrieval=False, dtype="float32")
    path.write_text(json.dumps({**data, **overrides}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "a,b,expected",
    [(3, 1, "both_correct"), (-3, -1, "both_wrong"), (3, -1, "always_a"),
     (-2, 1, "always_b"), (2, 0, "tie"), (0, -2, "tie"), (0, 0, "tie")],
)
def test_crossed_margins_and_answer_order(a, b, expected):
    row = decompose_row(_row("u", a, b))
    assert row["outcome"] == expected
    c, bias = row["c"], row["b"]
    assert (c + bias, c - bias) == (a, b)
    assert (c > abs(bias)) == (expected == "both_correct")
    assert (c < -abs(bias)) == (expected == "both_wrong")
    swapped = decompose_row(_row("u", b, a))
    assert (swapped["c"], swapped["b"]) == (c, -bias)


def test_branch_uses_its_own_answer_length_including_eos():
    same = decompose_row(_row("u", 3, -1), _probe("u"))
    assert same["first"]["c"] == 1 and same["first"]["b"] == 0
    assert same["rest"]["c"] == 0 and same["rest"]["b"] == 2
    # The shorter answer branches on EOS after one shared token. Normalizing
    # both options by the same length or averaging the suffix is incorrect.
    row = decompose_row(_row("v", -1, 2), _probe("v", (2, 4)))
    assert row["first"]["margin_a"] == -1 / 2 + 5 / 4
    assert row["first"]["margin_b"] == -3 / 4 + 7 / 2
    for k in ("margin_a", "margin_b", "c", "b"):
        assert row["first"][k] + row["rest"][k] == pytest.approx(row[k])


def test_factorial_cell_reversal_despite_unchanged_both_count():
    answer = {"rows": [_row("x", 3, -1), _row("y", 2, 2)]}
    y = _probe("y")
    y["branch"]["prompt_a"]["a"]["logp"] = -7
    tokens = {"rows": [y, _probe("x")]}
    summary = summarize_scores(answer, tokens, draws=500)
    overall = summary["overall"]
    assert summary["by_category"]["topic"] == overall
    assert overall["mean"]["both_correct_rate"] == overall["mean"]["first_both_rate"] == 0.5
    assert overall["first_both_lost"] == ["x"]
    assert overall["full_both_gained"] == ["y"]
    assert overall["ci95"]["both_correct_rate"] == [0.0, 1.0]
    assert "first_c" not in summarize_scores(answer, draws=10)["overall"]["mean"]
    with pytest.raises(ValueError, match="draws"):
        summarize_scores(answer, draws=0)


def test_paired_bootstrap_uses_ids_strata_and_reference(tmp_path):
    # Every candidate c is its reference c plus one. The paired CI must
    # collapse to one even though the individual model intervals are wide.
    ref = _model("reference", [_row("x", -2, -2), _row("y", 2, 2), _row("z", 5, 5, "other")])
    new = _model("active", [_row("z", 6, 6, "other"), _row("y", 3, 3), _row("x", -1, -1)])
    new["reader_muted"] = {"rows": [*ref["rows"][1:], _row("x", 1, 1)]}
    src = _write(tmp_path / "s.json", new, ref)
    result = decompose([src], reference="ref", draws=512, seed=7)
    assert result == decompose([src], reference="ref", draws=512, seed=7)
    baseline, candidate = result["models"]
    assert result["reference_sha256"] == baseline["model_sha256"] == "reference"
    assert baseline["overall"]["ci95"]["c"] == pytest.approx([1 / 3, 3])
    assert baseline["by_category"]["other"]["mean"]["c"] == 5
    assert candidate["minus_first_model"]["ci95"]["c"] == pytest.approx([1, 1])
    assert candidate["minus_first_model"]["flips"] == []
    delta = candidate["active_minus_muted"]
    assert delta["mean"]["both_correct_rate"] == pytest.approx(-1 / 3)
    assert [x["side"] for x in delta["flips"]] == ["a", "b"]
    with pytest.raises(ValueError, match="reference"):
        decompose([src], reference="unknown")


def test_cli_partial_probe_and_response_errors(tmp_path, monkeypatch):
    first = _model("a", [_row("x", 3, -1), _row("y", -1, -1)])
    second = _model("b", list(reversed(first["rows"])))
    first["reader_muted"] = {"rows": second["rows"]}
    src = _write(tmp_path / "a.json", first)
    other = _write(tmp_path / "b.json", second)
    probe = _write(tmp_path / "tokens.json", _model("a", [_probe("y"), _probe("x")]))
    dest = tmp_path / "reports" / "result.json"
    args = ["decompose", str(src), str(other), "--probe", str(probe), "--draws", "50", "--output"]
    monkeypatch.setattr(sys, "argv", [*args, str(dest)])
    main()
    one, two = json.loads(dest.read_text(encoding="utf-8"))["models"]
    assert one["overall"]["outcomes"]["both_wrong"] == 1
    assert one["overall"]["positive_c_without_both"] == ["x"]
    assert one["overall"]["first_both_lost"] == ["x", "y"]
    assert one["overall"]["mean"]["first_both_rate"] == 1
    assert "first_c" not in one["reader_muted"]["overall"]["mean"]
    assert "first_c" not in two["minus_first_model"]["mean"]
    assert "first" not in two["rows"][0]
    assert one["overall"]["mean"]["question_win_rate"] == 0.25
    for path in (src, probe):
        monkeypatch.setattr(sys, "argv", [*args, str(path)])
        with pytest.raises(SystemExit):
            main()


@pytest.mark.parametrize("field", ["model_sha256", "config_sha256", "tokenizer_sha256", "data_sha256"])
def test_probe_digests_required(tmp_path, field):
    src = _write(tmp_path / "base.json", _model("a", [_row("x", 1, 1)]))
    model = _model("a", [_probe("x")])
    model[field] = "different"
    extra = {field: "different"} if field == "data_sha256" else {}
    probe = _write(tmp_path / "probe.json", model, **extra)
    with pytest.raises(ValueError):
        decompose([src], probes=[probe])


def test_reject_invalid_or_misaligned_scores(tmp_path):
    for value in (float("nan"), float("inf"), True, 0.5, "1"):
        with pytest.raises(ValueError, match="probability"):
            decompose_row(dict(_row("x", 1, 1), aa=value))
    row = _row("x", 1, 1)
    for probe in (_probe("x", (1, 4)), _probe("y"), dict(_probe("x"), prefix_ids=[-1])):
        with pytest.raises(ValueError):
            decompose_row(row, probe)
    changed = _probe("x")
    changed["branch"]["prompt_b"]["a"]["id"] = 77
    with pytest.raises(ValueError, match="identities"):
        decompose_row(row, changed)
    for other in ([row, row], [dict(row, id="y")], [dict(row, category="other")], []):
        src = _write(tmp_path / "bad.json", _model("a", [row]), _model("b", other))
        with pytest.raises(ValueError):
            decompose([src], draws=5)
    with pytest.raises(ValueError, match="Empty"):
        decompose([])
