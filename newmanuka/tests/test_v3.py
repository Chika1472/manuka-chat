"""Regression checks for the v3 data split, causal decoder and response selection."""

import gzip
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from manuka.config import ModelConfig
from manuka.corpus import special_tokens, train_tokenizer
from manuka.data import load_rows
from manuka.engine import language_model_loss
from manuka.model import GPTScratch
from manuka.v3.evaluate import accuracy, contrasts, evaluate, measure, summarize
from manuka.v3.matching import MatchingBatches, matching_loss
from manuka.v3.memory import TokenMemory, build_memory, load_memory
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v3.prepare import checked_split, normalize, prepare, read_pairs, split_pairs
from manuka.v3.scoring import character_f1, score_pairs
from manuka.v3.train import DEFAULT_TRAIN, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "streamlit-dashboard"))
from manuka_inference import ManukaGenerator  # noqa: E402

SPECIAL = {"BOS": 1, "SEP": 2, "EOS": 3, "PAD": 0, "UNK": 4}
TINY = ModelConfig(32, 16, 2, 4, 2, max_len=32, dropout=0)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_duplicate_and_transitively_connected_pairs_stay_in_one_split():
    rows = [
        ("첫 질문", "첫 답", "a"),
        ("첫질문!", "첫 답...", "a"),
        ("둘째", "첫 답?", "b"),
        ("둘째", "셋째", "b"),
        ("셋째", "넷째", "c"),
        ("", "empty", ""),
        *[(f"Q{i}", f"A{i}", "a") for i in range(12)],
    ]
    splits = split_pairs(rows, 4)
    assert splits == split_pairs(rows, 4)
    assert sum(map(len, splits.values())) == 16
    seen = set()
    for group in splits.values():
        keys = {normalize(r[k]) for r in group for k in ("prompt", "response")}
        assert keys and keys.isdisjoint(seen)
        if "첫질문" in keys:
            assert "넷째" in keys
        seen |= keys
    assert normalize("Ａ? B") == normalize("ab")
    with pytest.raises(ValueError, match="three independent"):
        split_pairs(rows[:4], 1)


@pytest.fixture
def tiny_data(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    source = tmp_path / "questions.csv"
    source.write_text(
        "Q,A,label\n" + "".join(f"질문 {i},대답 {i}입니다.,0\n" for i in range(55)),
        encoding="utf-8-sig",
    )
    sp = train_tokenizer(source, base / "tiny", 512)
    cfg = {
        **asdict(TINY),
        "vocab_size": sp.get_piece_size(),
        "special_tokens": special_tokens(sp),
        "tokenizer_model": "tiny.model",
    }
    (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    network = GPTScratch(**asdict(ModelConfig.from_pretrain(cfg)))
    torch.save(network.state_dict(), base / "model.pt")
    data = tmp_path / "data"
    manifest = prepare(source, base, data)
    return base, data, source, cfg, manifest


def test_prepare_repeatable_and_checks_manifest(tiny_data):
    base, data, source, cfg, manifest = tiny_data
    assert prepare(source, base, data) == manifest
    assert sum(v["pairs"] for v in manifest["splits"].values()) == 55
    tokens = base / cfg["tokenizer_model"]
    with pytest.raises(ValueError, match="Tokenizer"):
        checked_split(data, "dev", cfg, source)
    split = checked_split(data, "dev", cfg, tokens)
    with gzip.open(split, "rb") as stream:
        row = json.loads(next(stream))
    assert row["labels"][0] == -100 and row["labels"][-1] == SPECIAL["EOS"]
    split.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        checked_split(data, "dev", cfg, tokens)


def test_accept_raw_0611_pairs(tmp_path):
    source = tmp_path / "pairs.jsonl.gz"
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        print(json.dumps({"prompt": "질문", "response": "응답", "pair_kind": "next_1"}), file=stream)
    assert list(read_pairs(source)) == [("질문", "응답", "next_1")]


def row(q, a, kind="0"):
    return {"input_ids": [1, q, 2, a, 3], "labels": [-100] * 3 + [a, 3], "pair_kind": kind}


@pytest.mark.parametrize("vary_answers", [False, True])
def test_choices_do_not_mix_categories_or_include_other_known_matches(vary_answers):
    rows = [row(5, 10), row(5, 11), row(6, 10), row(7, 12), row(8, 13), row(9, 14)]
    rows += [row(i, i + 5, "1") for i in range(15, 19)]
    pairs = list(contrasts(rows, 2, 3, 73, 32, vary_answers=vary_answers))
    known = set(pairs[::3])
    for i in range(0, len(pairs), 3):
        group = pairs[i : i + 3]
        assert len(set(group)) == 3
        assert not set(group[1:]) & known
        assert len({p[int(not vary_answers)] for p in group}) == 1
        assert all((q[1] >= 15) == (a[0] >= 20) for q, a in group)
    with pytest.raises(ValueError, match="distractors"):
        list(contrasts(rows[:2], 2, 4, 73, 32, vary_answers=vary_answers))


def test_reference_first_ties_do_not_inflate_accuracy():
    actual = accuracy(np.array([1, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 2]), 4)
    np.testing.assert_array_equal(actual, [0.25, 0.5, 0])


def test_scores_use_only_answer_tokens_and_match_unpadded_reference():
    model = GPTScratch(**asdict(TINY)).eval()
    pairs = [((1, 6, 2), (7, 3)), ((1, 8, 9, 2), (10, 11, 3)), ((1, 12, 2), (7, 3))]
    scores = score_pairs(model, pairs, SPECIAL, batch_size=2)
    for i, (q, a) in enumerate(pairs):

        def ce(prefix):
            logits = model(torch.tensor([prefix + a[:-1]]))[0, len(prefix) - 1 :]
            return F.cross_entropy(logits, torch.tensor(a), reduction="sum").item()

        true_loss = ce(q)
        assert scores["loss"][i] == pytest.approx(true_loss, abs=2e-6)
        assert scores["tokens"][i] == len(a)
        assert scores["pmi"][i] == pytest.approx((ce((1, 2)) - true_loss) / len(a), abs=2e-6)
    one = summarize(measure(model, [row(5, 6)], SPECIAL, choices=1))
    assert one["response_tokens"] == 2 and "answers_pmi" not in one
    with pytest.raises(ValueError, match="context"):
        score_pairs(model, [((1, 2), (7,) * 32)], SPECIAL)


def tiny_v3(checkpoint=False):
    return ManukaV3(
        TINY, MatchingConfig(layer=1, dimension=8), specials=SPECIAL, gradient_checkpointing=checkpoint
    )


def test_v3_legacy_initialization_is_exact_and_strict():
    torch.manual_seed(43)
    base = GPTScratch(**asdict(TINY)).eval()
    v3 = tiny_v3().eval()
    v3.load_backbone(base.state_dict())
    x = torch.tensor([[1, 8, 2, 11], [1, 7, 9, 2]])
    torch.testing.assert_close(v3(x), base(x), atol=0, rtol=0)
    with pytest.raises(ValueError, match="legacy"):
        v3.load_backbone(v3.state_dict())
    state = base.state_dict()
    del state["emb_norm.weight"]
    with pytest.raises(RuntimeError, match="emb_norm"):
        v3.load_backbone(state)
    with pytest.raises(ValueError, match="matching layer"):
        ManukaV3(TINY, MatchingConfig(layer=3), specials=SPECIAL)


@torch.no_grad()
def test_v3_prefix_is_causal_and_cache_keeps_roles_across_chunks():
    model = tiny_v3().eval()
    model.roles.normal_(std=0.1)
    x = torch.tensor([[1, 7, 2, 9, 9, 3], [1, 2, 8, 7, 2, 9]])
    mask = torch.ones_like(x)
    mask[1, 1] = 0
    full = model(x, attention_mask=mask)
    changed = x.clone()
    changed[:, 4:] = 11
    torch.testing.assert_close(model(changed, attention_mask=mask)[:, :4], full[:, :4])
    cache, parts = None, []
    for start, end in [(0, 2), (2, 4), (4, 5), (5, 6)]:
        logits, cache = model(x[:, start:end], attention_mask=mask[:, :end], past_kv=cache, use_cache=True)
        assert cache.responding[:, 0].tolist() == [end >= 3, end >= 5]
        parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-6, rtol=1e-5)
    first, cache = model(x[:1, :3], use_cache=True)
    second, _ = model(x[:1, 3:], past_kv=cache, use_cache=True)
    torch.testing.assert_close(torch.cat((first, second), 1), model(x[:1]))


def test_embeddings_ignore_padding_and_questions_cannot_read_answers():
    net = tiny_v3().eval()
    x = torch.tensor([[1, 8, 9, 2, 10, 3, 0], [1, 8, 9, 2, 11, 12, 3]])
    positions = torch.tensor([3, 10])
    hidden, questions = net.pair_features(x, positions)
    torch.testing.assert_close(questions[0], questions[1])
    torch.testing.assert_close(hidden[0], hidden[1])
    a = torch.tensor([[1, 7, 8, 2, 8, 9, 3, 0]])
    _, short = net.pair_features(a[:, :4], torch.tensor([3]), reverse_start=0)
    _, full = net.pair_features(a, torch.tensor([3]), reverse_start=0)
    torch.testing.assert_close(short, full)
    torch.testing.assert_close(torch.linalg.vector_norm(short, dim=-1), torch.ones(1))
    pairs = [((1, 8, 9, 2), (7, 8, 3)), ((1, 8, 9, 2), (7, 3))]
    scores = score_pairs(net, pairs, SPECIAL)
    expected = net.matching.scale * (questions[0] * short[0]).sum()
    assert scores["similarity"][0] == pytest.approx(expected.item(), abs=2e-5)
    combined = (
        scores["pmi"] * np.sqrt(scores["tokens"])
        + net.matching.reverse_weight * scores["reverse"]
        + net.matching.weight * scores["similarity"]
    )
    np.testing.assert_allclose(scores["combined"], combined)
    for key, values in score_pairs(net, pairs, SPECIAL, batch_size=1).items():
        np.testing.assert_allclose(scores[key], values, atol=3e-5)


def test_in_batch_mask_excludes_recorded_positives_and_supports_singleton(tmp_path):
    path = tmp_path / "train.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for q, a in [(5, 6), (7, 8), (5, 8), (9, 10)]:
            print(json.dumps(row(q, a)), file=f)
    rows = load_rows(path, "sft", max_len=32, vocab_size=32, pad_id=0)
    collate = MatchingBatches(rows, 2, SPECIAL)
    first, last = collate(torch.tensor([0, 1, 3]))
    # (5, 8) appears only outside this batch. Never penalize the model for matching it.
    assert first.ignore.tolist() == [[False, True], [False, False]]
    assert first.reverse.inputs[:, :4].tolist() == [[1, 6, 2, 5], [1, 8, 2, 7]]
    assert first.reverse.targets.tolist() == [5, 3, 7, 3]
    assert last.ignore.tolist() == [[False]]
    net = tiny_v3(checkpoint=True)
    loss = matching_loss(net, first.to(torch.device("cpu")), 0.0, 1, weight=0.1)
    loss.backward()
    for parameter in (net.roles, net.projection[1].weight, net.blocks[0].attn.q_proj.weight):
        assert (
            parameter.grad is not None
            and parameter.grad.isfinite().all()
            and parameter.grad.abs().sum() > 0
        )
    solo = matching_loss(net, last, 0.0, 0, weight=0.1)
    expected = language_model_loss(net, last.lm) + 0.2 * language_model_loss(net, last.reverse)
    torch.testing.assert_close(solo, expected)
    with pytest.raises(ValueError, match="two pairs"):
        MatchingBatches(rows, 1, SPECIAL)


@pytest.mark.parametrize("baseline", [False, True])
def test_tiny_training_export_evaluation_and_generation(tiny_data, tmp_path, baseline):
    base, data, _, _, _ = tiny_data
    output = tmp_path / "result"
    config = replace(DEFAULT_TRAIN, epochs=1, batch_size=5, accum=2, gradient_checkpointing=True)
    matching = None if baseline else MatchingConfig(layer=1, dimension=8)
    run = train(output, base=base, data=data, config=config, matching=matching, device="cpu")
    assert run["best_epoch"] == 1 and np.isfinite(run["best_val_loss"])
    assert len(run["initial_learning_rates"]) == (1 if baseline else 3)
    with pytest.raises(FileExistsError):
        train(output, base=base, data=data, config=config, matching=matching, device="cpu")
    scores = evaluate(output, data, "dev", "cpu", choices=3)
    result = summarize(scores)
    assert result["nll"] == pytest.approx(run["best_val_loss"], abs=2e-6)
    assert ("answers_combined" in result) != baseline
    assert 0 <= result["prompts_pmi"] <= 1
    gen = ManukaGenerator(output, device="cpu")
    sample = gen.generate_reply("질문입니다", seed=21, max_new_tokens=5)
    assert sample.token_count <= 5
    again = gen.generate_reply("질문입니다", seed=21, max_new_tokens=5)
    assert again.text == sample.text
    assert gen.generate_reply("질문", seed=7, candidate_count=1, max_new_tokens=2).token_count <= 2
    with pytest.raises(ValueError, match="candidate_count"):
        gen.generate_reply("질문", candidate_count=0)
    assert gen._select_reply([1, 5, 2], [[3], [3]]) == []
    assert gen._select_reply([1, 5, 2], [[7, 3], [7, 3], [3]]) == [7]
    assert gen._select_reply([1, 5, 2], [[7, 3], [8, 3]]) in ([7], [8])
    short = gen.generate_reply("질문입니다", max_ctx=4, max_new_tokens=8, candidate_count=3, seed=9)
    assert short.token_count + short.prompt_token_count <= 2


def test_interpolated_distribution_merges_duplicate_token_ids():
    keys = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    memory = TokenMemory(torch.zeros(2), torch.eye(2), keys, torch.tensor([1, 1, 2]), scale=5.0, weight=0.2)
    logits = torch.tensor([[1.0, 0.5, -0.5]]).expand(257, 3)
    mixed = memory(torch.tensor([[1.0, 0.0]]).expand(257, 2), logits)
    expected = logits.softmax(-1) * 0.8
    weights = torch.tensor([5.0, 5.0, 0.0]).softmax(0)
    expected[:, 1] += 0.2 * weights[:2].sum()
    expected[:, 2] += 0.2 * weights[2]
    torch.testing.assert_close(mixed.softmax(-1), expected)
    torch.testing.assert_close(mixed.logsumexp(1), logits.logsumexp(1))


def test_memory_uses_train_only_and_is_bound_to_the_weights(tiny_data, tmp_path, monkeypatch):
    base, data, _, _, _ = tiny_data
    model = tmp_path / "memory-run"
    cfg = replace(DEFAULT_TRAIN, epochs=1, batch_size=8)
    train(model, base=base, data=data, config=cfg, matching=MatchingConfig(layer=1), device="cpu")
    assert load_memory(model, "cpu") is None
    assert build_memory(model, data, dimension=8, device="cpu").is_file()
    memory = load_memory(model, "cpu")
    with gzip.open(data / "train.jsonl.gz", "rb") as f:
        gold = [v for item in map(json.loads, f) for v in item["labels"] if v >= 0]
    assert sorted(memory.values.tolist()) == sorted(gold)
    with pytest.raises(FileExistsError):
        build_memory(model, data, device="cpu")
    raw = evaluate(model, data, "dev", "cpu", choices=3, use_memory=False)
    adjusted = evaluate(model, data, "dev", "cpu", choices=3)
    nll_only = evaluate(model, data, "dev", "cpu", choices=1)
    assert not np.allclose(raw["loss"], adjusted["loss"])
    np.testing.assert_allclose(adjusted["loss"], nll_only["loss"], atol=2e-5)
    gen = ManukaGenerator(model, device="cpu")
    chosen = gen._select_reply
    first_candidates = []

    def record(prompt, candidates):
        first_candidates.append(candidates[0])
        return chosen(prompt, candidates)

    monkeypatch.setattr(gen, "_select_reply", record)
    for n in (1, 4):
        gen.generate_reply("질문", max_new_tokens=7, min_new_tokens=5, candidate_count=n, seed=918)
    assert first_candidates[0] == first_candidates[1]
    with (model / "model.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="weights"):
        load_memory(model, "cpu")


def test_reverse_layout_with_unequal_spans_and_gradient_checkpointing(tmp_path):
    path = tmp_path / "source.jsonl.gz"
    x = [1, 10, 11, 12, 2, 20, 21, 3]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        print(json.dumps({"input_ids": x, "labels": [-100] * 5 + [20, 21, 3]}), file=f)
        print(json.dumps(row(7, 8)), file=f)
    rows = load_rows(path, "sft", max_len=32, vocab_size=32, pad_id=0)
    batch = MatchingBatches(rows, 2, SPECIAL)(torch.arange(2))[0]
    assert batch.lm.inputs[0, :7].tolist() == x[:-1]
    assert batch.reverse.inputs[0, :7].tolist() == [1, 20, 21, 2, 10, 11, 12]
    assert batch.reverse.targets.tolist() == [10, 11, 12, 3, 7, 3]
    normal, checkpoint = tiny_v3(), tiny_v3(checkpoint=True)
    checkpoint.load_state_dict(normal.state_dict())
    for net in (normal, checkpoint):
        matching_loss(net, batch, 0.0, 2, weight=0.03).backward()
    for a, b in zip(normal.parameters(), checkpoint.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


def test_character_f1_and_filtering_copy_candidates():
    assert character_f1("공부   했어?", "공부했어!") == 1
    assert character_f1("ABC", "ＡＣ") == pytest.approx(0.8)
    assert character_f1("", "내용") == 0
    assert character_f1("가나다", "가아다") == pytest.approx(2 / 3)

    gen = ManukaGenerator.__new__(ManukaGenerator)
    gen.eos = SPECIAL["EOS"]
    messages = {(1, 5, 2): "커피 마시고 싶다.", (6, 3): "커피 마시고 싶어요.", (7, 3): "한 잔 어때요?"}
    gen.decode_text = lambda ids: messages[tuple(ids)]
    assert gen._select_reply([1, 5, 2], [[6, 3], [7, 3], [8, 9]]) == [7]
    assert gen._select_reply([1, 5, 2], [[8, 9], [10]]) == [8, 9]


def test_batch_sampling_isolates_bans_and_invalid_rows():
    gen = ManukaGenerator.__new__(ManukaGenerator)
    gen.pad, gen.bos, gen.sep, gen.eos, gen.unk = range(5)
    logits = torch.tensor([[10.0, 10.0, 10.0, 8.0, 10.0, 7.0, 6.0]]).expand(4, -1).clone()
    logits[3].fill_(-torch.inf)
    actual = gen._sample_batch(
        logits,
        [[5], [], [6], []],
        [False, False, True, False],
        [None] * 4,
        top_k=1,
        no_repeat_ngram_size=1,
    )
    assert actual == [6, 5, 3, 3]
    assert gen.sample_next_token(logits[1], [], min_new_tokens=1, allow_eos=True, top_k=1) == 5


def test_multi_candidate_cache_can_diverge_after_shared_prefix():
    net = tiny_v3().eval()
    prefix = torch.tensor([[1, 8, 2]])
    _, cache = net(prefix, use_cache=True)
    suffix = torch.tensor([[7, 8], [10, 12], [21, 22]])
    expanded = cache.expand_candidates(3)
    assert expanded.layers[0][0].data_ptr() == cache.layers[0][0].data_ptr()
    actual, _ = net(suffix, past_kv=expanded, use_cache=True)
    together = net(torch.cat((prefix.expand(3, -1), suffix), dim=1))
    torch.testing.assert_close(actual, together[:, -2:])


def test_paired_report_weights_by_token_and_resamples_repeated_answers():
    from benchmarks.v3 import paired_deltas

    refs = np.array([1, 1, 2])
    control = dict(
        tokens=np.array([1, 3, 2]),
        loss=np.array([2, 4, 6]),
        hits=np.array([0, 1, 1]),
        answers_normalized=np.array([0, 0, 0]),
        prompts_normalized=np.ones(3),
    )
    v3 = dict(
        tokens=control["tokens"],
        loss=np.array([1, 3, 5]),
        hits=np.array([1, 2, 1]),
        answers_combined=np.array([1, 0, 1]),
        prompts_combined=np.ones(3),
    )
    result = paired_deltas(control, v3, refs)
    assert result["answer_clusters"] == 2
    assert result["nll"]["difference"] == -0.5
    assert result["token_accuracy"]["difference"] == pytest.approx(2 / 6)
    assert result["answers"]["difference"] == pytest.approx(2 / 3)
    assert result["prompts"]["ci95"] == [0.0, 0.0]


@pytest.mark.parametrize("baseline", [False, True])
def test_merge_keeps_a_single_decoder_and_all_projection_axes(tiny_data, tmp_path, baseline):
    from manuka.v3.merge import merge

    base, data, _, _, _ = tiny_data
    sources = [tmp_path / "first", tmp_path / "second"]
    for seed, folder in enumerate(sources):
        train(
            folder,
            base=base,
            data=data,
            config=replace(DEFAULT_TRAIN, seed=seed, epochs=1, batch_size=10),
            matching=None if baseline else MatchingConfig(layer=1, dimension=7),
            device="cpu",
        )
    build_memory(sources[0], data, dimension=8, device="cpu")
    target = tmp_path / "merged"
    with pytest.raises(ValueError, match="at least two"):
        merge(target, sources[:1])
    with pytest.raises(ValueError, match="distinct"):
        merge(target, sources[:1] * 2)
    rng = torch.random.get_rng_state()
    report = merge(target, sources)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert [m["seed"] for m in report["members"]] == [0, 1]
    assert not (target / "memory.pt").exists()
    with pytest.raises(FileExistsError):
        merge(target, sources)
    models = [ManukaGenerator(p, device="cpu").model for p in [*sources, target]]
    net = models[-1]
    assert net.head.weight is net.tok_emb.weight
    assert report["parameters"] == sum(p.numel() for p in net.parameters())
    for key, t in net.named_parameters():
        values = [m.get_parameter(key) for m in models[:2]]
        expected = torch.cat(values) if key == "projection.1.weight" else torch.stack(values).mean(0)
        torch.testing.assert_close(t, expected, rtol=0, atol=0)
    if not baseline:
        assert net.matching.dimension == 14
    build_memory(target, data, dimension=8, device="cpu")
    scores = evaluate(target, data, "dev", "cpu", choices=3)
    assert np.isfinite(scores["loss"]).all()
    second_cfg = sources[1] / "config.json"
    cfg = json.loads(second_cfg.read_text())
    cfg["training"]["base_sha256"] = "other"
    second_cfg.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="base weights"):
        merge(tmp_path / "bad", sources)


def test_rare_distractors_are_found_even_after_a_repetitive_random_sample():
    rows = [row(5, 10)] * 200 + [row(6, 11), row(7, 12), row(8, 13)]
    for vary_answers in (False, True):
        pairs = list(contrasts(rows, 2, 4, 73, 32, vary_answers=vary_answers))
        assert len(pairs) == 4 * len(rows)
        assert len(set(pairs[:4])) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@torch.inference_mode()
def test_v3_cuda_native_norm_preserves_cached_logits():
    torch.manual_seed(73)
    model = tiny_v3().eval().cuda()
    x = torch.tensor([[1, 6, 9, 2, 10, 11], [1, 9, 2, 15, 11, 8]], device="cuda")
    full = model(x)
    model.enable_fast_inference()
    first, cache = model(x[:, :4], use_cache=True)
    last, _ = model(x[:, 4:], past_kv=cache, use_cache=True)
    torch.testing.assert_close(torch.cat([first, last], 1), full, rtol=1e-5, atol=1e-5)


def test_generation_comparison_resamples_complete_prompts():
    from benchmarks.v3_generation import paired_overlap

    report = paired_overlap([0, 0.25, 0.8], [0.5, 0.75, 0.3], ["repeat", "repeat", "other"])
    assert report["prompt_clusters"] == 2
    assert report["difference"] == pytest.approx(1 / 6)
    assert report["ci95"] == [-0.5, 0.5]
    with pytest.raises(ValueError, match="per prompt"):
        paired_overlap([0.0], [0, 0], ["repeat", "repeat"])
