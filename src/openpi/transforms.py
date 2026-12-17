from collections.abc import Callable, Mapping, Sequence
import dataclasses
import re
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import numpy as np
from openpi_client import image_tools

from openpi.models import tokenizer as _tokenizer
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize
import jax.numpy as jnp

DataDict: TypeAlias = at.PyTree
NormStats: TypeAlias = _normalize.NormStats


T = TypeVar("T")
S = TypeVar("S")


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: at.PyTree[str]

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)
        return jax.tree.map(lambda k: flat_item[k], self.structure)


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    def __call__(self, data: DataDict) -> DataDict:
        if self.prompt is not None and "prompt" not in data:
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
class PrependPrompt(DataTransformFn):
    """Deploy-time prompt prefix from the checkpoint's deploy_metadata.json `prompt_prefix` (MetaBC: `<quality=success>`),
    so a station client that sends the bare task instruction still conditions the policy as it was trained."""

    prefix: str | None

    def __call__(self, data: DataDict) -> DataDict:
        if self.prefix and "prompt" in data:
            prompt = data["prompt"]
            prompt = prompt.item() if isinstance(prompt, np.ndarray) else str(prompt)
            if not prompt.startswith(self.prefix):
                data["prompt"] = np.asarray(f"{self.prefix} {prompt}".strip())
        return data


def prompt_prefix_override(override: str | None, sidecar_prefix: str | None) -> str | None:
    """Serve-time choice of the prompt prefix (env OPENPI_PROMPT_PREFIX, set per server start by the station app).
    Unset or blank -> the sidecar's `prompt_prefix` (the checkpoint's own default); `none` -> no prefix at all (a
    tag-in-front model then gets quality_idx -1, i.e. no quality token); anything else -> that text, e.g.
    `<quality=failure>`."""
    if override is None or not override.strip():
        return sidecar_prefix
    override = override.strip()
    return None if override.lower() == "none" else override


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int

    def __call__(self, data: DataDict) -> DataDict:
        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        return data


@dataclasses.dataclass(frozen=True)
class SubsampleActions(DataTransformFn):
    stride: int

    def __call__(self, data: DataDict) -> DataDict:
        data["actions"] = data["actions"][:: self.stride]
        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data



@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    """Repack delta actions into absolute action space."""
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state = jnp.asarray(data["state"])    # assumed to be a JAX array
        actions = jnp.asarray(data["actions"])  # assumed to be a JAX array
        mask = jnp.asarray(self.mask)  # boolean array of shape (dims,)
        dims = mask.shape[-1]

        # compute the absolute offsets: shape (..., dims)
        abs_offset = jnp.where(mask, state[..., :dims], 0)
        # insert a length-1 chunk axis so we can broadcast over the chunk dimension
        abs_offset = abs_offset[..., None, :]  # equivalent to expand_dims(axis=-2)

        # use `.at` to add to the first `dims` of the last axis
        actions = actions.at[..., :dims].add(abs_offset)

        data["actions"] = actions
        return data

QUALITY_TAGS = ("<quality=success>", "<quality=failure>")  # row 0 / row 1 of Pi0.quality_embed


def split_quality_tag(prompt: str) -> tuple[int, str]:
    """Matt's tag-in-front gate: only a prompt that STARTS with exactly one of QUALITY_TAGS gets a row (0 success / 1 failure)
    and the tag stripped; anything else -> -1 and the prompt unchanged (ExpertBC path)."""
    for row, tag in enumerate(QUALITY_TAGS):
        if prompt.startswith(tag):
            return row, prompt[len(tag):].lstrip()
    return -1, prompt


@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False
    # Pi0Config.quality_token_in_front: emit `quality_idx` (0/1/-1) and tokenize the prompt WITHOUT the leading tag.
    quality_token: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")
        
        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        extra = {}
        if self.quality_token:
            row, prompt = split_quality_tag(prompt)
            extra["quality_idx"] = np.int32(row)

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks, **extra}


@dataclasses.dataclass(frozen=True)
class TokenizeFASTInputs(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if not isinstance(prompt, str):
            prompt = prompt.item()

        state, actions = data["state"], data.get("actions")
        tokens, token_mask, ar_mask, loss_mask = self.tokenizer.tokenize(prompt, state, actions)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "token_ar_mask": ar_mask,
            "token_loss_mask": loss_mask,
        }


@dataclasses.dataclass(frozen=True)
class ExtractFASTActions(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer
    action_horizon: int
    action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data:
            return data
        # Model outputs are saved in "actions", but for FAST models they represent tokens.
        tokens = data.pop("actions")
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), self.action_horizon, self.action_dim)
        return {
            **data,
            "actions": actions,
        }


@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}

@dataclasses.dataclass(frozen=True)
class QualityDomainPrefixPrompt(DataTransformFn):
    """Stage-2 prompt `<quality=success|failure> <domain=sim|real> <task>` from the `quality` (1 success / 0 failure) and
    `domain` (0 real / 1 sim) columns written by yam/pretrain/assemble_v21.py --repo. Classifier-free-guidance style
    dropout so the bare task is learned too: with `field_dropout=False` (v1/v2) the whole prefix is dropped with
    probability `dropout_p`; with `field_dropout=True` (v3) quality and domain are dropped independently, each with
    `dropout_p`, so inference can guide on one axis alone. Drop decisions are deterministic in (seed, global frame
    `index`). `prompt_remap` canonicalises task strings first (v3: ABC-sim rollout prompts -> the teleop task names, so
    the quality token is not confounded with prompt phrasing). Telemetry: `prefix_dropped` (anything dropped),
    `quality_dropped`, `domain_dropped` (0/1). Training-only."""

    tasks: dict[int, str]
    dropout_p: float = 0.3
    seed: int = 0
    field_dropout: bool = False
    prompt_remap: dict[str, str] | None = None
    include_domain: bool = True  # False: quality-only prefix `<quality=..> <task>`

    def __call__(self, data: DataDict) -> DataDict:
        task = self.tasks[int(data["task_index"])]
        if self.prompt_remap:
            task = self.prompt_remap.get(task, task)
        idx = int(data["index"])
        if self.field_dropout:
            drop_q = bool(np.random.default_rng([self.seed, idx, 1]).random() < self.dropout_p)
            drop_d = bool(np.random.default_rng([self.seed, idx, 2]).random() < self.dropout_p)
        else:
            drop_q = drop_d = bool(np.random.default_rng([self.seed, idx]).random() < self.dropout_p)
        parts = []
        if not drop_q:
            parts.append(f"<quality={'success' if int(data['quality']) == 1 else 'failure'}>")
        if not drop_d and self.include_domain:
            parts.append(f"<domain={'sim' if int(data['domain']) == 1 else 'real'}>")
        parts.append(task)
        return {**data, "prompt": " ".join(parts), "prefix_dropped": np.int32(drop_q or drop_d),
                "quality_dropped": np.int32(drop_q), "domain_dropped": np.int32(drop_d)}


# Loss/telemetry groups of the stage-2 `source` column (abc|molmo|oopsie_<lab>|absim|absim_teleop|yam_real).
SOURCE_GROUPS = ("abc", "oopsie", "absim", "absim_teleop", "yam_real")


def source_group(source: str) -> int:
    if source in ("abc", "molmo"):
        return 0
    if source.startswith("oopsie_"):
        return 1
    if source == "absim":
        return 2
    if source == "absim_teleop":
        return 3
    if source == "yam_real":  # real YAM harvest repos (assemble_v21 label yamreal)
        return 4
    raise ValueError(f"unknown source {source!r}")


@dataclasses.dataclass(frozen=True)
class SourceGroupFromColumn(DataTransformFn):
    """Adds `source_group` (index into SOURCE_GROUPS) from the stage-2 `source` column for per-source loss."""

    def __call__(self, data: DataDict) -> DataDict:
        return {**data, "source_group": np.int32(source_group(str(data["source"])))}


@dataclasses.dataclass(frozen=True)
class StateDropout(DataTransformFn):
    """Zeroes the (normalized) state with probability `p` per sample. Applied right after Normalize so a dropped state
    equals the zero padding / the normalized mean region, not an out-of-range raw value. Training-only."""

    p: float = 0.1

    def __call__(self, data: DataDict) -> DataDict:
        # Unseeded: workers are spawned processes, each with fresh numpy entropy.
        if self.p > 0 and np.random.random() < self.p:
            data = {**data, "state": np.zeros_like(data["state"])}
        return data


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data

@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")


def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")


def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    """Transform the structure of a nested dictionary using a set of patterns.

    The transformation is defined using the `patterns` dictionary. The keys are the
    input keys that should be matched and the values are the new names inside the output
    dictionary. If the value is None, the input key is removed.

    Both keys and values should represent flattened paths using '/' as the separator.
    Keys can be regular expressions and values can include backreferences to the
    matched groups (see `re.sub` for more details). Note that the regular expression
    must match the entire key.

    The order inside the `patterns` dictionary is important. Only the first pattern that
    matches the input key will be used.

    See unit tests for more examples.

    Args:
        patterns: A mapping from old keys to new keys.
        tree: The nested dictionary to transform.

    Returns:
        The transformed nested dictionary.
    """
    data = flatten_dict(tree)

    # Compile the patterns.
    compiled = {re.compile(k): v for k, v in patterns.items()}

    output = {}
    for k in data:
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # Use the original key if no match is found.
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # Validate the output structure to make sure that it can be unflattened.
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )