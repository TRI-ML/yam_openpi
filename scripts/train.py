import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import openpi.transforms as _transforms


def maybe_init_distributed():
    """Multi-host: one JAX process per node (OPENPI_NPROC>1). Must run before any other jax call."""
    import os

    n = int(os.environ.get("OPENPI_NPROC", "1"))
    if n <= 1:
        return
    jax.distributed.initialize(
        coordinator_address=os.environ["OPENPI_COORD_ADDR"],
        num_processes=n,
        process_id=int(os.environ["OPENPI_PROC_ID"]),
        local_device_ids=list(range(int(os.environ.get("OPENPI_LOCAL_DEVICES", "8")))),
    )
    logging.info(
        f"jax.distributed: process {jax.process_index()}/{jax.process_count()} "
        f"local_devices={jax.local_device_count()} global_devices={jax.device_count()}"
    )


def is_main_process() -> bool:
    return jax.process_index() == 0


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming and (ckpt_dir / "wandb_id.txt").exists():
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, name=config.exp_name, resume="allow", project=config.project_name, entity=config.wandb_entity)   # "must" refuses to resume a run that wandb marked crashed
    elif resuming:
        # resumed from a checkpoint mirror that has no wandb id (wandb was disabled, or the id file never synced):
        # start a fresh run rather than crash; the step counter continues from the checkpoint.
        logging.warning("resuming without wandb_id.txt in %s: starting a new wandb run", ckpt_dir)
        wandb.init(name=f"{config.exp_name}_resumed", config=dataclasses.asdict(config), project=config.project_name, entity=config.wandb_entity)
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
            entity=config.wandb_entity,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None,
                                     quality_lr_scale=config.outcome_embed_lr_scale if getattr(config.model, "quality_token_in_front", False) else None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions] | tuple[_model.Observation, _model.Actions, dict],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        per_sample = jnp.mean(model.compute_loss(rng, observation, actions, train=True), axis=-1)
        return jnp.mean(per_sample), per_sample

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions, *extras = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, per_sample), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
        "lr": config.lr_schedule.create()(state.step),
    }
    extras = extras[0] if extras else {}
    if "source_group" in extras:  # per-source loss as sum/count, reduced over the log interval in main()
        for i, name in enumerate(_transforms.SOURCE_GROUPS):
            m = (extras["source_group"] == i).astype(jnp.float32)
            info[f"loss_sum/{name}"] = jnp.sum(per_sample * m)
            info[f"loss_cnt/{name}"] = jnp.sum(m)
    if "data_skipped" in extras:  # failed sample reads replaced by another index (SkipBadSamples); summed in main()
        info["data/skipped_samples"] = jnp.sum(extras["data_skipped"]).astype(jnp.float32)
    for k in ("prefix_dropped", "quality_dropped", "domain_dropped"):
        if k in extras:
            info[f"prefix/{k.replace('prefix_', '')}_frac"] = jnp.mean(extras[k].astype(jnp.float32))
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    maybe_init_distributed()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        max_to_keep=config.max_to_keep,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled and is_main_process())

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    def _local(x):  # this process's first addressable shard (== the whole array on a single host)
        return np.asarray(x.addressable_shards[0].data) if hasattr(x, "addressable_shards") else np.asarray(x)

    local_imgs = {k: _local(v) for k, v in batch[0].images.items()}
    # multi-host data check: every process should see a DIFFERENT local batch (hash printed per process)
    import hashlib

    act_hash = hashlib.sha1(_local(batch[1]).tobytes()).hexdigest()[:12]
    logging.info(
        f"[multihost-check] process {jax.process_index()} local actions shape {_local(batch[1]).shape} sha1 {act_hash}"
    )
    if is_main_process():
        images_to_log = [
            wandb.Image(np.concatenate([img[i] for img in local_imgs.values()], axis=1))
            for i in range(min(5, len(next(iter(local_imgs.values())))))
        ]
        wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
        disable=not is_main_process(),
    )

    # Telemetry: dataset composition once (YAM_ASSEMBLY_JSON from yam/pretrain/assemble_v21.py) + perf/* every log interval.
    import json as _json
    import os as _os
    import time as _time

    _asm = _os.environ.get("YAM_ASSEMBLY_JSON")
    if _asm and _os.path.exists(_asm) and is_main_process() and wandb.run is not None:
        with open(_asm) as _f:
            _a = _json.load(_f)
        _src = _a.get("sources", {})
        _stage2 = all("end_frame" in v for v in _src.values())  # assemble_v21.py --repo: one entry per source label
        _comp = {
            "dataset/total_episodes": _a.get("total_episodes"),
            "dataset/total_frames": _a.get("total_frames"),
            "dataset/total_tasks": _a.get("total_tasks"),
            "dataset/num_sources": len(_src),
            "dataset/molmo_episodes": _src.get("molmo_yam_v3", {}).get("episodes", 0),
            "dataset/molmo_frames": _src.get("molmo_yam_v3", {}).get("frames", 0),
            "dataset/abc_episodes": sum(v["episodes"] for k, v in _src.items() if k != "molmo_yam_v3"),
            "dataset/abc_frames": sum(v["frames"] for k, v in _src.items() if k != "molmo_yam_v3"),
        }
        if _stage2:
            _comp = {k: v for k, v in _comp.items() if not k.startswith(("dataset/molmo_", "dataset/abc_"))}
            for _k, _v in _src.items():
                _comp.update({f"dataset/{_k}/{f}": _v[f] for f in ("episodes", "frames", "success_episodes", "failure_episodes")})
        wandb.run.summary.update(_comp)
        wandb.log(_comp, step=start_step)
        wandb.config.update(
            {
                "dataset_sources": {
                    k: {kk: vv for kk, vv in v.items() if kk != "source_episode_ids"} for k, v in _src.items()
                },
                "dataset_dropped": _a.get("dropped", {}),
            },
            allow_val_change=True,
        )
        logging.info(f"dataset composition: {_comp}")
    _t_prev = _time.monotonic()
    _loader_wait = 0.0
    _skipped_total = 0.0  # since this (re)start
    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            if "data/skipped_samples" in reduced_info:  # mean over the interval -> sum, plus a running total
                # device_get hands back read-only numpy scalars: no in-place ops
                reduced_info["data/skipped_samples"] = float(reduced_info["data/skipped_samples"]) * len(infos)
                _skipped_total += reduced_info["data/skipped_samples"]
                reduced_info["data/skipped_samples_total"] = _skipped_total
            for name in _transforms.SOURCE_GROUPS:
                if f"loss_sum/{name}" in reduced_info:
                    s, c = reduced_info.pop(f"loss_sum/{name}"), reduced_info.pop(f"loss_cnt/{name}")
                    if c > 0:
                        reduced_info[f"loss/{name}"] = s / c
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            if is_main_process():
                pbar.write(f"Step {step}: {info_str}")
            _now = _time.monotonic()
            _n = config.log_interval if step > start_step else 1
            _step_t = (_now - _t_prev) / _n
            try:
                _mem = max(d.memory_stats()["bytes_in_use"] for d in jax.local_devices()) / 2**30
            except Exception:
                _mem = float("nan")
            reduced_info.update(
                {
                    "perf/step_time_s": _step_t,
                    "perf/samples_per_s": config.batch_size / _step_t if _step_t > 0 else 0.0,
                    "perf/loader_wait_s": _loader_wait / _n,
                    "perf/gpu_mem_max_gb": _mem,
                }
            )
            _t_prev = _now
            _loader_wait = 0.0
            if is_main_process():
                wandb.log(reduced_info, step=step)
            infos = []
        _t0 = _time.monotonic()
        batch = next(data_iter)
        _loader_wait += _time.monotonic() - _t0

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
