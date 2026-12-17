"""Matt's tag-in-front port (Pi0Config.quality_token_in_front): prompt gate, token placement, optimizer group, base-checkpoint load."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

import openpi.models.model as _model
import openpi.models.pi0_config as _pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as _wl
import openpi.transforms as _transforms


def test_split_quality_tag_gate():
    assert _transforms.split_quality_tag("<quality=success> toast the bread") == (0, "toast the bread")
    assert _transforms.split_quality_tag("<quality=failure> toast the bread") == (1, "toast the bread")
    assert _transforms.split_quality_tag("toast the bread") == (-1, "toast the bread")  # ExpertBC: no tag, untouched
    assert _transforms.split_quality_tag("toast <quality=success> bread") == (-1, "toast <quality=success> bread")  # not at the start
    assert _transforms.split_quality_tag("<quality=high> x") == (-1, "<quality=high> x")  # unknown value: no token


def test_tokenize_prompt_strips_tag_and_emits_row():
    tok = _tokenizer.PaligemmaTokenizer(max_len=48)
    on = _transforms.TokenizePrompt(tok, quality_token=True)
    off = _transforms.TokenizePrompt(tok)
    tagged = on({"prompt": "<quality=failure> make coffee"})
    plain_on = on({"prompt": "make coffee"})
    plain_off = off({"prompt": "make coffee"})
    assert int(tagged["quality_idx"]) == 1
    assert int(plain_on["quality_idx"]) == -1
    np.testing.assert_array_equal(tagged["tokenized_prompt"], plain_off["tokenized_prompt"])  # tag text never tokenised
    assert "quality_idx" not in plain_off  # flag off: output unchanged


def test_prefix_has_one_extra_leading_token_only_with_flag():
    base = _pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy", pi05=True, action_horizon=8)
    with_tok = _pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy", pi05=True, action_horizon=8, quality_token_in_front=True)
    lengths = {}
    for name, cfg in (("base", base), ("qtok", with_tok)):
        model = nnx.eval_shape(cfg.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        obs, _ = cfg.inputs_spec(batch_size=2)
        # params and inputs both abstract -> tracers, so indexing quality_embed works without instantiating SigLIP/Gemma
        tokens, mask, ar = jax.eval_shape(lambda st, o, gd=graphdef: nnx.merge(gd, st).embed_prefix(o), state, obs)
        lengths[name] = tokens.shape[1]
        assert ar.shape[0] == tokens.shape[1] == mask.shape[1]
    assert lengths["qtok"] == lengths["base"] + 1
    assert "quality_embed" in nnx.state(nnx.eval_shape(with_tok.create, jax.random.key(0))).to_pure_dict()
    assert "quality_embed" not in nnx.state(nnx.eval_shape(base.create, jax.random.key(0))).to_pure_dict()
    assert with_tok.inputs_spec()[0].quality_idx is not None
    assert base.inputs_spec()[0].quality_idx is None


def test_quality_token_masked_when_no_tag():
    # the leading slot's input_mask is quality_idx >= 0: a -1 row contributes a padding token, so no-tag batches see no new input
    qidx = jnp.array([0, 1, -1])
    mask = (qidx >= 0)[:, None]
    np.testing.assert_array_equal(np.asarray(mask)[:, 0], [True, True, False])
    rows = jnp.zeros((2, 4))[jnp.clip(qidx, 0, 1)]
    assert rows.shape == (3, 4)  # -1 clips to row 0 but is masked out above


def test_optimizer_groups_quality_at_scaled_lr_no_wd():
    sched = _optimizer.CosineDecaySchedule(warmup_steps=0, peak_lr=1e-3, decay_steps=10, decay_lr=1e-3)
    tx = _optimizer.create_optimizer(_optimizer.AdamW(weight_decay=0.1, clip_gradient_norm=1e9), sched, quality_lr_scale=40.0)
    params = {"a": {"w": jnp.ones((2,))}, "quality_embed": jnp.ones((2, 2))}
    grads = {"a": {"w": jnp.full((2,), 1e-3)}, "quality_embed": jnp.full((2, 2), 1e-3)}
    state = tx.init(params)
    upd, _ = tx.update(grads, state, params)
    # adam's first step moves each coordinate by ~lr (sign of the gradient), plus weight decay for the default group only
    assert np.isclose(float(upd["quality_embed"][0, 0]), -40e-3, rtol=0.05)  # 40x the base lr, no decay term
    assert np.isclose(float(upd["a"]["w"][0]), -(1e-3 + 1e-3 * 0.1), rtol=0.05)  # base lr + wd 0.1 x param 1.0 x lr
    plain = _optimizer.create_optimizer(_optimizer.AdamW(), sched)
    assert isinstance(plain, optax.GradientTransformation)


def test_base_checkpoint_may_lack_quality_embed():
    ref = {"PaliGemma": {"x": jax.ShapeDtypeStruct((2,), jnp.float32)}, "quality_embed": jax.ShapeDtypeStruct((2, 3), jnp.float32)}
    loaded = {"PaliGemma": {"x": jnp.ones((2,))}}
    merged = _wl._merge_params(loaded, ref, missing_regex=".*lora.*|.*quality_embed.*")  # noqa: SLF001
    assert set(merged) == {"PaliGemma", "quality_embed"}
    merged_strict = _wl._merge_params(loaded, ref, missing_regex=".*lora.*")  # noqa: SLF001
    assert "quality_embed" not in merged_strict  # the old regex would have failed the later equality check


def test_observation_roundtrip_keeps_quality_idx():
    obs = _model.Observation.from_dict({"image": {"a": np.zeros((1, 4, 4, 3), np.float32)}, "image_mask": {"a": np.ones((1,), bool)},
                                        "state": np.zeros((1, 2), np.float32), "quality_idx": np.array([1], np.int32)})
    assert int(obs.quality_idx[0]) == 1
    assert obs.to_dict()["quality_idx"][0] == 1


def test_compute_loss_traces_with_quality_token():
    # the whole pi05 forward (prefix with the leading token + suffix, attention mask, flow loss) composes abstractly
    cfg = _pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy", pi05=True, action_horizon=8, quality_token_in_front=True)
    model = nnx.eval_shape(cfg.create, jax.random.key(0))
    graphdef, state = nnx.split(model)
    obs, actions = cfg.inputs_spec(batch_size=2)
    loss = jax.eval_shape(lambda st, o, a, gd=graphdef: nnx.merge(gd, st).compute_loss(jax.random.key(1), o, a), state, obs, actions)
    assert loss.shape == (2, 8)


def test_prepend_prompt_prefix_once():
    pre = _transforms.PrependPrompt("<quality=success>")
    assert pre({"prompt": "make coffee"})["prompt"].item() == "<quality=success> make coffee"
    assert pre({"prompt": np.asarray("<quality=success> make coffee")})["prompt"].item() == "<quality=success> make coffee"
    assert _transforms.PrependPrompt(None)({"prompt": "make coffee"})["prompt"] == "make coffee"  # ExpertBC: untouched
    assert "prompt" not in pre({"state": np.zeros(14)})


def test_prompt_prefix_override():
    f = _transforms.prompt_prefix_override
    assert f(None, "<quality=success>") == "<quality=success>"  # unset: the checkpoint's own prefix
    assert f("  ", "<quality=success>") == "<quality=success>"
    assert f("<quality=failure>", "<quality=success>") == "<quality=failure>"
    assert f("none", "<quality=success>") is None and f("NONE", None) is None
    # the chosen tag selects the embedding row; no prefix leaves the tag-in-front model without a quality token
    assert _transforms.split_quality_tag(_transforms.PrependPrompt(f("<quality=failure>", "<quality=success>"))({"prompt": "sort"})["prompt"].item())[0] == 1
    assert _transforms.split_quality_tag(_transforms.PrependPrompt(f("none", "<quality=success>"))({"prompt": "sort"})["prompt"])[0] == -1
