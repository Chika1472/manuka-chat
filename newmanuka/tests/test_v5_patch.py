"""Cold checks with synthetic token IDs and a tiny recurrent CPU decoder."""

import json
import sys

import pytest
import torch

from benchmarks import v5_patch as patch
from manuka.config import ModelConfig
from manuka.v3.model import MatchingConfig
from manuka.v5.loop import LoopConfig
from manuka.v5.model import ManukaV5


SPECIALS = {"BOS": 1, "SEP": 2, "PAD": 0, "EOS": 3, "UNK": 4}
CFG = {"special_tokens": SPECIALS, "max_len": 16}


class Tokenizer:
    def encode(self, texts, **kwargs):
        return [list(map(int, text.split())) for text in texts]


def _case(uid, qa, qb, a, b):
    return dict(id=uid, category="toy", prompt_a=qa, prompt_b=qb, answer_a=a, answer_b=b)


CASES = [
    _case("shared", "5 6", "8 7", "11 12 13 17", "11 12 14 16"),
    _case("direct", "6", "9", "8 10", "11 12"),
    _case("longer", "5 7", "8 9 6", "11 13", "11 14"),
    _case("eos", "6 7", "6 8", "15", "15 19"),
]


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(19)
        model = ManukaV5(
            ModelConfig(32, 16, 6, 4, 2, max_len=16),
            MatchingConfig(layer=2, dimension=8),
            specials=SPECIALS,
            loop=LoopConfig(3, 4, 3),
            prompt_rank=4,
            read_rank=8,
        ).eval()
        model.roles.normal_(std=0.2)
        model.loop_gates[0].fill_(0.4)
        model.reader.out.weight.normal_(std=0.1)
        model.prompt_attention.out.weight.normal_(std=0.1)
        return model


def test_align_questions_and_stop_before_divergence():
    aligned, skipped = patch._examples(CASES, Tokenizer(), CFG)
    assert skipped == [{"id": "longer", "prompt_lengths": [2, 3]}]
    shared, direct, eos = aligned
    assert shared["inputs"] == [(1, 5, 6, 2, 11, 12), (1, 8, 7, 2, 11, 12)]
    assert shared["tokens"] == [13, 14]
    assert shared["sep"] == 3 and shared["current"] == 5
    assert direct["sep"] == direct["current"] == 2
    assert eos["tokens"] == [3, 19] and eos["answer_prefix"] == [15]
    with pytest.raises(ValueError, match="differ"):
        patch._examples([dict(CASES[0], answer_b=CASES[0]["answer_a"])], Tokenizer(), CFG)


@torch.inference_mode()
def test_bidirectional_hook_controls_and_actual_single_row_logits(net):
    aligned, _ = patch._examples(CASES, Tokenizer(), CFG)
    result = patch._measure(net, aligned)
    assert max(result["controls"].values()) < 1e-6
    assert result["distinct_positions"]["cases"] == 2
    assert result["coincident_positions"]["cases"] == 1
    for row, item in zip(result["rows"], aligned, strict=True):
        a, b = item["tokens"]
        for host, ids in enumerate(item["inputs"]):
            z = net(torch.tensor([ids]))[0, -1]
            assert row["clean"][host] == pytest.approx(float(z[a] - z[b]), abs=1e-6)
        patched = row["patched"]
        assert patched["pre_final_norm/current"] == pytest.approx(row["clean"][::-1])
        if item["current"] == item["sep"]:
            for name in patch._sites(net):
                assert patched[f"{name}/current"] == patched[f"{name}/sep"]
        else:
            assert patched["pre_final_norm/sep"] == row["clean"]

    # Only the last gate is closed. Patching the first or second invocation
    # instead of the third would change the score despite the closed gate.
    effects = result["overall"]["effects"]
    assert effects["first_span_output/current"]["mean_abs_shift"] > 0
    assert effects["last_repeat_before_gate/current"]["mean_abs_shift"] == 0
    net.loop_gates[-1].fill_(-0.6)
    opened = patch._measure(net, aligned)["overall"]["effects"]
    assert opened["last_repeat_before_gate/current"]["mean_abs_shift"] > 0
    assert opened["pre_reader/current"] != opened["post_span/current"]


def test_recovery_projects_both_directions_and_omits_undefined_ratios():
    rows = [
        {"id": "first", "clean": [2, -1], "patched": {"site": [-1, 2]}},
        {"id": "second", "clean": [1, 0], "patched": {"site": [1, 0]}},
    ]
    summary = patch._summary(rows)
    assert summary["directions"] == 4 and summary["both_correct"] == 1
    assert summary["mean_change"] == 2 and summary["largest_case_weight"] == 0.9
    effect = summary["effects"]["site"]
    assert effect["recovery"] == 0.9
    assert effect["closer_to_donor"] == 2
    assert effect["relative_error"] == pytest.approx(0.1**0.5)
    assert effect["leave_one_out_range"] == [0, 1]
    assert effect["without_top_two"] is None
    extra = {"id": "third", "clean": [-4, 0], "patched": {"site": [0, -4]}}
    stress = patch._summary(rows + [extra])
    assert stress["top_two_ids"] == ["third", "first"]
    assert stress["top_two_weight"] == pytest.approx(25 / 26)
    assert stress["effects"]["site"]["without_top_two"] == 0
    zero = patch._summary([{"clean": [1, 1], "patched": {"site": [1, 1]}}])
    assert zero["effects"]["site"]["recovery"] is None
    assert zero["effects"]["site"]["leave_one_out_range"] is None
    assert zero["effects"]["site"]["relative_error"] is None
    assert patch._summary([])["cases"] == 0


@torch.inference_mode()
def test_isolate_reader_then_remove_all_question_paths(net):
    # The only operation now capable of moving information from the question
    # to the answer is the reader, applied just after the loop gate.
    for block in net.blocks:
        block.attn.out_proj.weight.zero_()
    net.prompt_attention.out.weight.zero_()
    aligned, _ = patch._examples([CASES[0]], Tokenizer(), CFG)
    result = patch._measure(net, aligned, question_control=True)["distinct_positions"]
    assert result["mean_abs_gap"] > 0
    assert result["effects"]["pre_reader/current"]["recovery"] == 0
    assert result["effects"]["post_span/current"]["recovery"] == 1
    assert result["effects"]["post_span/sep"]["recovery"] == 0
    # The reader taps the matching layer before the loop and retains that
    # source separately. Patching the question later must not overwrite it.
    assert result["effects"]["post_matching/question"]["recovery"] == 1
    assert result["effects"]["first_span_output/question"]["recovery"] == 0
    assert result["effects"]["pre_reader/question"]["recovery"] == 0
    net.reader.out.weight.zero_()
    muted = patch._measure(net, aligned)["distinct_positions"]
    assert muted["mean_abs_gap"] == 0
    assert all(effect["recovery"] is None for effect in muted["effects"].values())


@pytest.mark.parametrize("loop", [LoopConfig(1, 1, 1), LoopConfig(3, 4, 2), LoopConfig(5, 6, 2)])
@torch.inference_mode()
def test_question_and_sep_swaps_are_complementary_without_common_answer_or_reader(loop):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(113)
        model = ManukaV5(
            ModelConfig(32, 16, 6, 4, 2, max_len=16),
            MatchingConfig(layer=2, dimension=8),
            specials=SPECIALS,
            loop=loop,
        ).eval()
        model.loop_gates.fill_(0.5)
    direct = _case("direct", "5 7 6", "8 7 9", "10", "11")
    aligned, _ = patch._examples([direct, CASES[1]], Tokenizer(), CFG)
    rows = patch._measure(model, aligned, question_control=True)["rows"]
    # Each row is just BOS, question, SEP. At any complete decoder boundary
    # swapping one part equals swapping the other with donor and host reversed.
    # A repeated branch with a separately saved host anchor is not a boundary.
    sites = {"input", "pre_matching", "post_matching", "first_span_output", "pre_final_norm"}
    if loop.end < model.n_layers:
        sites.update(("post_span", "pre_final_block"))
    for row in rows:
        for site in sites:
            assert row["patched"][f"{site}/question"] == row["patched"][f"{site}/sep"][::-1]


def test_swap_labels_reverses_contrasts_preserving_recovery(net):
    original = CASES[0]
    reverse = _case(
        "reversed", original["prompt_b"], original["prompt_a"], original["answer_b"], original["answer_a"]
    )
    aligned, _ = patch._examples([original, reverse], Tokenizer(), CFG)
    first, second = patch._measure(net, aligned)["rows"]
    assert first["clean"] == pytest.approx([-z for z in reversed(second["clean"])])
    for name, pair in first["patched"].items():
        assert pair == pytest.approx([-z for z in reversed(second["patched"][name])])


@pytest.mark.parametrize("after", [True, False])
def test_hook_cleanup_on_failure(net, after):
    x = torch.tensor([[1, 5, 2], [1, 6, 2]])
    before = net(x)

    def fail():
        net(x)
        raise RuntimeError("interrupted")

    site = patch._Site(net.blocks[1], after=after)
    with pytest.raises(RuntimeError, match="interrupted"):
        patch._patch_forward(fail, site, torch.arange(2), torch.tensor([2, 2]), torch.tensor([1, 0]))
    torch.testing.assert_close(net(x), before, atol=0, rtol=0)


def test_cli_records_alignment_and_rejects_overwriting_inputs(net, monkeypatch, tmp_path):
    data, output = tmp_path / "cases.jsonl", tmp_path / "report.json"
    data.write_text("".join(json.dumps(row) + "\n" for row in CASES), encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    cfg = {
        **CFG,
        "model_type": "manuka_v5",
        "training": {"model_sha256": "fixture"},
        "loop": {"start": 3, "end": 4, "passes": 3},
        "tokenizer_model": "fixture.model",
    }
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model / cfg["tokenizer_model"]).write_bytes(b"fixture")
    monkeypatch.setattr(patch, "load_model", lambda *a, **k: (net, cfg))
    monkeypatch.setattr(patch, "checkpoint_tokenizer", lambda *a: Tokenizer())
    argv = ["patch", str(model), "--data", str(data), "--question-control", "--output"]
    monkeypatch.setattr(sys, "argv", [*argv, str(output)])
    precision = torch.get_float32_matmul_precision()
    patch.main()
    assert torch.get_float32_matmul_precision() == precision
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["total_cases"] == 4 and report["aligned_cases"] == 3
    assert report["read_rank"] == 8 and report["matching_layer"] == 2
    assert report["question_control"]
    assert report["controls"]["question_input_max_abs_error"] == 0
    assert report["controls"]["late_question_max_abs_error"] == 0
    assert report["overall"]["effects"]["pre_final_norm/current"]["recovery"] == pytest.approx(1)
    for path in (data, model / "sub" / "report.json"):
        monkeypatch.setattr(sys, "argv", [*argv, str(path)])
        with pytest.raises(SystemExit):
            patch.main()
