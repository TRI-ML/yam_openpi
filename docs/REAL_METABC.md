# Real-world MetaBC fine-tunes (2026-11-29)

Six pi0.5 fine-tunes on the harvest tasks PlaceTeaBagInTeapot, ToastBread, MakeCoffee, SortUtensils, BuildSprinkler, HangMugs,
from the YAM pretrain step 66699 (ABC-130k + MolmoAct2, no harvest data; `s3://tri-ml-datasets-uw2/tri-yam/eval_checkpoints/pi05/pi05_yam_abc_mm2_h32_pretrain/66699`,
the init of every deployed `pi05_yam_st_*_h32_66699`). Configs `pi05_yam_rw_{expert,meta}_{10,25,50}` in `src/openpi/training/config.py`.

| | ExpertBC `rw_expert_<pct>` | MetaBC `rw_meta_<pct>` |
|---|---|---|
| data | 20 / 50 / 100 successful teleop demos per task for `_10` / `_25` / `_50` (10 / 25 / 50% of the canonical 200-success sets, nested subsets), plain task prompt | the same demos tagged `<quality=success>` + the whole failure pool (failed teleop, failed eval rollouts, failed RL) tagged `<quality=failure>` |
| batch | 64 (fsdp 8) | 64, exactly 50 / 50 success / failure per batch (`strata_mix`, needs `<repo>/meta/episode_strata.jsonl`) |
| prompt | task instruction | quality-only prefix (`meta_prefix_domain=False`, dropout 0) |
| model | pi0.5, horizon 32 | + Matt's tag-in-front: `quality_token_in_front` (zero-init 2-row `quality_embed` before the image tokens, own AdamW group at 40 x lr = 1e-3, wd 0) |
| schedule | 1k warmup, then constant 2.5e-5 for 100k steps; EMA 0.99; checkpoint every 5k, all kept | same |

**Tag in front, ported from metabc-rl `abc_patch/TAG_IN_FRONT.md`.** A prompt that starts with exactly `<quality=success>` or
`<quality=failure>` is stripped of the tag and one learned token (row 0 / 1 of `Pi0.quality_embed`) is placed at the front of the
prefix; any other prompt gets no token, so ExpertBC is unchanged. The pi0 prefix (images + text) is fully bidirectional already, so
the point is the dedicated zero-initialised token trained at a fast lr, not visibility. The base checkpoint lacks the param (kept at
zero on load); saved checkpoints carry it; `create_trained_policy` auto-detects it. Check after training:
`python scripts/quality_embed_norms.py <ckpt>/params` (Matt's reference: norms ~1.0 success / 1.4 failure, cosine ~0; zeros = the
prompt never matched the gate).

**Eval prompt.** MetaBC checkpoints must be served with `<quality=success> <task instruction>` (the failure probe:
`<quality=failure> …`); ExpertBC with the bare instruction. yam_eval sends the instruction string, so the MetaBC station config
prepends the tag.

**Launch (identical recipe on every backend, `~/pi05_sm_scripts/rw/`):** `rw_common.sh` defines the env `sm_entry.sh MODE=finetune`
reads (`TRAIN_REPO`, `DATA_TRAIN_URI` = `<DATA_ROOT>/yam_rw_<arm>_<pct>_v21/train`, `DATA_COMPLETE_URI`, `INIT_URI`, `CK_URI` =
`tri-yam/train_runs/pi05_yam_rw/<exp>/checkpoints/<cfg>/<exp>`, `FSDP_DEVICES=8`). `launch_rw.sh` = SageMaker p5 (~14 h / run);
`launch_rw_dgx.sh <node> <run>` = a free 8-GPU DGX node via the repo checkout + uv venv (~22-28 h); `launch_rw_aws5.sh <run>` =
aws-anthony-5 running the same image under docker (~25-30 h, needs batch 64 to fit 8 x 40 GB; S3 creds exported from puget's SSO
and expire with it). All run bf16 matmuls with fp32 master params; A100 vs H100 differ only at rounding level.
