"""CPU checks for frozen adapter inputs and v4 intent matching."""

import pytest
import torch

from manuka.config import ModelConfig
from manuka.corpus import pack_pair
from manuka.v3.model import ManukaV3, MatchingConfig
from manuka.v4.embeddings import extract_embeddings, intent_vectors
from manuka.v4.model import ManukaV4

SPECIAL = {"PAD": 0, "BOS": 1, "SEP": 2, "EOS": 3, "UNK": 4}
TINY = ModelConfig(32, 16, 3, 4, 2, max_len=24)


@pytest.fixture
def model():
    net = ManukaV3(TINY, MatchingConfig(layer=2, dimension=8), specials=SPECIAL)
    with torch.no_grad():
        net.roles.normal_(std=0.2)
    return net.eval()


def row(question, answer, category="a"):
    return pack_pair({"pair_kind": category}, question, answer, SPECIAL, TINY.max_len)


@pytest.fixture
def rows():
    return [
        row([7, 8, 9], [7, 8, 9]),
        row([5], [7, 8, 9], "b"),
        row([7, 8, 9], [14, 15]),
        row([6, 7], [12]),
    ]


@pytest.mark.parametrize("batch_size", [1, 2, 128])
def test_cached_vectors_match_full_v3_in_both_directions(model, rows, batch_size):
    result = extract_embeddings(model, rows, SPECIAL, batch_size=batch_size)
    assert result.labels.tolist() == [0, 1, 0, 0]
    assert result.question_ids.tolist() == [0, 1, 0, 2]
    assert result.answer_ids.tolist() == [0, 0, 1, 2]
    for vectors in (result.questions, result.answers):
        assert vectors.dtype == torch.float32
        torch.testing.assert_close(vectors.norm(dim=1), torch.ones(len(rows)))
    for i, item in enumerate(rows):
        ids = item["input_ids"]
        sep = ids.index(2)
        reverse = [1, *ids[sep + 1 : -1], 2, *ids[1:sep], 3]
        _, expected = model.pair_features(torch.tensor([ids, reverse]), torch.tensor([0]), reverse_start=1)
        torch.testing.assert_close(result.questions[i], expected[0])
        torch.testing.assert_close(result.answers[i], expected[1])


def test_only_unique_prefixes_run_through_matching_layer(model, rows):
    batches = []
    model.tok_emb.register_forward_pre_hook(lambda _, args: batches.append(args[0].tolist()))
    model.blocks[2].register_forward_pre_hook(lambda *_: pytest.fail("Ran past the matching layer"))
    extract_embeddings(model, rows, SPECIAL, batch_size=2)
    assert batches == [
        [[1, 5, 0], [1, 6, 7]],
        [[1, 7, 8, 9]],
        [[1, 12, 0], [1, 14, 15]],
        [[1, 7, 8, 9]],
    ]


def test_cache_is_frozen_but_can_train_an_adapter(model, rows):
    v4 = ManukaV4(TINY, model.matching, specials=SPECIAL).eval()
    v4.load_v3(model.state_dict())
    with torch.no_grad():
        v4.adapter.up.weight.normal_(std=0.1)
    with torch.inference_mode():
        result = extract_embeddings(v4, rows, SPECIAL)
    # Even if a trained adapter is attached, the cache must contain its inputs.
    torch.testing.assert_close(result, extract_embeddings(model, rows, SPECIAL))
    assert all(t.device == v4.roles.device and not t.requires_grad and not t.is_inference() for t in result)
    (v4.adapter(result.questions) * v4.adapter(result.answers)).sum().backward()
    assert v4.adapter.up.weight.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in v4.named_parameters() if not name.startswith("adapter."))


def test_reject_invalid_embedding_inputs(model, rows):
    with pytest.raises(ValueError, match="positive batch size"):
        extract_embeddings(model, rows, SPECIAL, batch_size=0)
    with pytest.raises(ValueError, match="at least one"):
        extract_embeddings(model, [], SPECIAL)
    with pytest.raises(ValueError, match="masked"):
        extract_embeddings(model, [{**rows[0], "labels": rows[0]["input_ids"]}], SPECIAL)
    with pytest.raises(ValueError, match="SEP"):
        extract_embeddings(model, [row([6], [7, 2])], SPECIAL)
    with pytest.raises(ValueError, match="eval"):
        extract_embeddings(model.train(), rows, SPECIAL)


@torch.no_grad()
def test_intent_vectors_match_adapted_projection_and_hidden_mean(model):
    v4 = ManukaV4(TINY, model.matching, specials=SPECIAL).eval()
    v4.load_v3(model.state_dict())
    v4.adapter.up.weight.normal_(std=0.2)
    prompts = [(7, 8, 9), (5,), (7, 8, 9), (6, 7)]
    # The next block sees exactly the role-adjusted hidden states at the
    # matching layer. Use full v4 dialogue passes as an independent reference.
    hidden = []
    handle = v4.blocks[2].register_forward_pre_hook(lambda _, args: hidden.append(args[0]))
    expected = []
    for prompt in prompts:
        x = torch.tensor([[1, *prompt, 2, 17, 3]])
        _, projected = v4.pair_features(x, torch.tensor([0]))
        mean = hidden.pop()[0, 1 : 1 + len(prompt)].mean(0)
        expected.append(torch.cat((projected[0], mean / mean.norm())) / 2**0.5)
    handle.remove()
    v4.blocks[2].register_forward_pre_hook(lambda *_: pytest.fail("Ran past the matching layer"))
    seen = []
    v4.tok_emb.register_forward_pre_hook(lambda _, args: seen.append(args[0].tolist()))
    result = intent_vectors(v4, prompts, batch_size=2)
    assert seen == [[[1, 5, 0], [1, 6, 7]], [[1, 7, 8, 9]]]
    assert result.device.type == "cpu" and result.dtype == torch.float32
    torch.testing.assert_close(result, torch.stack(expected))
    torch.testing.assert_close(result.norm(dim=1), torch.ones(len(prompts)))
    v4.enable_fast_inference()
    torch.testing.assert_close(intent_vectors(v4, prompts), result)
    torch.testing.assert_close(intent_vectors(v4, [prompts[0]]), result[:1])


@pytest.mark.parametrize("layer", [1, 2])
@torch.no_grad()
def test_intermediate_mean_is_the_third_equal_weight_feature_in_one_pass(layer):
    model = ManukaV4(TINY, MatchingConfig(layer=3, dimension=8), specials=SPECIAL).eval()
    model.roles.normal_(std=0.2)
    model.adapter.up.weight.normal_(std=0.2)
    prompts = [(7, 8, 9), (5,), (7, 8, 9), (6, 7)]
    original = intent_vectors(model, prompts, batch_size=2)
    assert original.shape == (4, 24)
    torch.testing.assert_close(
        original, intent_vectors(model, prompts, batch_size=2, intermediate_layer=None), atol=0, rtol=0
    )

    # An unpadded dialogue supplies the reference state after the role addition.
    earlier = []
    handle = model.blocks[layer].register_forward_pre_hook(lambda _, args: earlier.append(args[0]))
    expected = []
    for prompt in prompts:
        model(torch.tensor([[1, *prompt, 2, 17, 3]]))
        mean = earlier.pop()[0, 1 : len(prompt) + 1].mean(0)
        expected.append(mean / mean.norm())
    handle.remove()
    expected = torch.stack(expected)

    calls = []
    for block in model.blocks:
        block.register_forward_pre_hook(lambda module, _: calls.append(module))
    result = intent_vectors(model, prompts, batch_size=2, intermediate_layer=layer)
    assert calls == list(model.blocks) * 2
    assert result.device.type == "cpu" and result.dtype == torch.float32
    assert result.shape == (4, 40)
    torch.testing.assert_close(result[:, :24], original * (2 / 3) ** 0.5)
    torch.testing.assert_close(result[:, 24:], expected / 3**0.5)
    torch.testing.assert_close(result @ result.T, (2 * (original @ original.T) + expected @ expected.T) / 3)
    model.enable_fast_inference()
    torch.testing.assert_close(intent_vectors(model, prompts, intermediate_layer=layer), result)


@pytest.mark.parametrize("invalid", [-1, 0, 2, 3, 1.5, True, "1"])
def test_intermediate_layer_must_precede_matching_layer(model, invalid):
    with pytest.raises(ValueError, match="intermediate_layer"):
        intent_vectors(model, [(8,)], intermediate_layer=invalid)


def test_intent_vectors_are_detached_and_require_content_only(model):
    assert not intent_vectors(model, [(8,)]).requires_grad
    for invalid in ([], [()], [(1, 5)], [(5, 2)], [(0,)], [(32,)], [(7,) * TINY.max_len]):
        with pytest.raises(ValueError):
            intent_vectors(model, invalid)
    with pytest.raises(ValueError, match="positive batch size"):
        intent_vectors(model, [(7,)], batch_size=0)
    with pytest.raises(ValueError, match="eval"):
        intent_vectors(model.train(), [(7,)])
