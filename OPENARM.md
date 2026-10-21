# Fast-WAM on OpenArm Pillow

For a fresh inference machine, follow [the uv deployment guide](deployment/README.md).
It builds this checkout's `.venv` and prepares `deployment_assets/`; it does not
require the legacy `/workspace/FastWAM` training checkout.

Fork: https://github.com/stevenaya/FastWAM, branch `openarm-pillow-runtime`.
The 100k run completed with exit code 0 on 2026-09-13. The original training
checkout and weights remain unchanged; this fork includes its source changes
and the shared OpenArm policy-runtime adapter added on 2026-10-02.

Official repository: https://github.com/yuantianyuan01/FastWAM

Baseline revision: `7faa71108368fbb3b6885649f112af607427a2d4`.
This integration uses the original Fast-WAM variant, not Optional IDM. Both
video and action experts are trained. Deployment uses the action-only path;
it does not generate future video. A smoke test verifies execution, not robot
task success. Do offline evaluation before connecting trained outputs to hardware.

## Storage and data

- Project and isolated Python 3.10 environment: `/workspace/FastWAM` and `.venv`.
- All model weights and training runs: `/mnt/syno127/volume1/stevenaya/fast_wam`.
- `checkpoints` in the project is only a symlink to that storage.
- Original dataset: `/mnt/syno127/volume1/openarm-dataset/N17/converted/pillow-0702-filtered`.
- Original modality: `/mnt/syno127/volume1/stevenaya/groot/N17/modality.json`.
- Source selection: GR00T menu `pillow_0702`, dataset `pillow_selected0702_final`.
- Private dataset: `data/pillow_0702`. Metadata and Parquet are separate copies.
  Videos are read through a symlink; nothing writes into the original videos.
- `preparation.json` records source metadata checksums and a seed-42 episode split:
  2297 training and 121 validation episodes. Normalization uses training episodes only.

Camera baseline: `head_left`, `wrist_left`, `wrist_right`. The other head camera
and ceiling camera are not used. The OpenArm cam-v2 crops are retained, followed
by Fast-WAM resizing and the RoboTwin-style 384x320 three-camera mosaic.
Training uses 9 video frames at offsets 0,4,...,32 and 32 actions at 30 Hz.
Only current state and current images are provided for deployment.

State/action order is unchanged from the dataset:
`right_arm[7], right_gripper, left_arm[7], left_gripper`.
Joint actions are relative to the current state; gripper targets remain absolute.
Normalization is upstream z-score with its [-5,5] clipping, not GR00T percentile
normalization. Deployment returns absolute actions in original dataset units.

## Environment and preparation

```bash
cd /workspace/FastWAM
source scripts/openarm_env.sh
taskset -c "$CPU_SET" python scripts/prepare_openarm_models.py
taskset -c "$CPU_SET" python scripts/preprocess_action_dit_backbone.py \
  --model-config "$DIFFSYNTH_MODEL_BASE_PATH/openarm_model.yaml" \
  --output "$DIFFSYNTH_MODEL_BASE_PATH/openarm_action_dit.pt" \
  --device cuda --dtype bfloat16
taskset -c "$CPU_SET" python scripts/precompute_text_embeds.py task=openarm_pillow_100k
taskset -c "$CPU_SET" python scripts/check_openarm_data.py
```

Wan2.2-TI2V-5B and UMT5 weights are reused read-only from the existing DreamZero
cache. The action backbone is initialized by the upstream interpolation script;
its action input/output layers and the 16D state projection start fresh.
The dataset is already prepared. `scripts/prepare_openarm.py` only accepts a new
output directory to avoid overwriting an existing preparation.

## Training

The task config is `configs/task/openarm_pillow_100k.yaml`. GPU visibility defaults
to 0,1,2,3; CPU affinity is limited to logical CPUs 0-31, with 4 loader workers per
rank and bounded BLAS/OpenMP threads. Override `CPU_SET` for another allocation.
The current upstream tensor core requires gradient checkpointing disabled.

The formal run uses 4 GPUs, batch 4 per GPU and accumulation 2 (global batch 32),
100,000 optimizer steps, AdamW LR 1e-4, 5% warmup, cosine decay and BF16 ZeRO-2.

```bash
cd /workspace/FastWAM
bash scripts/start_openarm_tmux.sh
tmux attach -t fastwam_pillow_100k
```

Detach with Ctrl-b then d. This survives terminal/SSH disconnection, but not the
container/Slurm allocation ending. The launcher prints the run directory. It
contains `train.log`, resolved `config.yaml`, `dataset_stats.json`, offline W&B
logs, inference previews and checkpoints. `exit_code` appears when training exits.

Weight-only checkpoints: `checkpoints/weights/step_010000.pt` and every 10k steps.
Full resumable checkpoints: `checkpoints/state/step_010000/` (optimizer and sampler).

```bash
OUTPUT_DIR=/mnt/syno127/volume1/stevenaya/fast_wam/runs/RECOVERY_RUN \
  bash scripts/train_openarm.sh \
  resume=/mnt/syno127/volume1/stevenaya/fast_wam/runs/RUN/checkpoints/state/step_010000
```

`max_steps=100000` means total optimizer steps, including restored steps.
Hydra overrides such as `batch_size=2` are accepted by both launchers.

## Deployment smoke test

Use a separate GPU allocation; do not compete with the running four-card job.

```bash
source scripts/openarm_env.sh
CUDA_VISIBLE_DEVICES=0 taskset -c "$CPU_SET" python scripts/serve_openarm.py \
  --run-dir /mnt/syno127/volume1/stevenaya/fast_wam/runs/RUN \
  --checkpoint /mnt/syno127/volume1/stevenaya/fast_wam/runs/RUN/checkpoints/weights/step_010000.pt
```

The server binds localhost:18010. `GET /health` reports the loaded step and action
order. `POST /infer` takes an NPZ body (`allow_pickle=False`) with `state` float32
shape [16], `prompt` a scalar string, and the three camera keys as uint8 RGB HWC
arrays at original resolution. It returns JSON with absolute `actions` [32,16],
`fps`, `checkpoint_step`, and `latency_ms`. There is no actuator connection.

```bash
python scripts/test_openarm_server.py
```

This sends the real observation prepared by the data check twice and saves the
responses in `artifacts/openarm_checks/server_checks.json`. Known Pillow prompts
use the cached T5 embeddings. New prompts must be cached with the upstream text
precompute script (`+override_instruction='...'`) before deployment.

## Scoped changes

OpenArm data/serving helpers and configs are separate from the original model.
One upstream processor shape assertion converts both sides to tuples; comparing
`torch.Size` to a Python list otherwise rejects equal dimensions.
Throughput logging includes gradient accumulation, the final checkpoint is not
saved twice when it coincides with the save interval, and normal training exit
closes Accelerate trackers/process groups.
Data checks cover episode split, source metadata, first-frame pixel equality,
state normalization, finite tensors, action shapes and unclipped action roundtrip.

## Verified on four A100 80GB GPUs

- Real data tests: matching train/deploy pixels and state, max unclipped action
  roundtrip error 4.47e-8, disjoint episode splits, unchanged source metadata.
- Three optimizer steps completed; action/video losses were both finite. Step 3
  total loss 2.2831. Full states and weight-only files saved successfully.
- Saved step-2 checkpoint loaded strictly by the HTTP server. Two real observation
  requests returned finite [32,16] actions. Uncompiled 10-step latency was about
  908 ms cold / 505 ms warm. These are smoke timings, not a production benchmark.
- Full step-3 optimizer/scheduler/sampler/RNG state restored on four GPUs; two
  updates with batch 4 and accumulation 2 succeeded. Peak allocated GPU memory
  was about 45.05 GiB. This batch probe changes batch geometry and is not an
  exact-data-order continuation; the formal run starts fresh.
- Records: `/mnt/syno127/volume1/stevenaya/fast_wam/validation` and
  `runs/pillow_resume_probe_b4/resume_check.json` under the same storage root.

## Shared OpenArm Policy Runtime

`open_eval/policy_server.py` reuses `scripts.serve_openarm.OpenArmPolicy`, including
the training camera transforms, cached T5 prompt format, state normalization and
absolute action decoding. No HTTP hop is used in the evaluation workspace.
The backend returns the full `[32,16]` action sequence through `ModelSession`.
The evaluation caller owns pacing, windows, reset boundaries, chunk IDs and logs.
Socket inputs use `shm_ring_v1` only; direct Dora uses Arrow through the same caller
session. The old `Session`/Arrow-file socket API is not supported. Immutable text
embeddings are retained on reset; executor plans are cleared.

Runtime contract: `reazon-research/openarm-eval-workspace` commit
`e6b2801` and its pinned node/model submodules. Use that set together, not arbitrary
node branch tips. This wrapper follows the same model-only boundary as its
GR00T and OpenPI entrypoints.

From the evaluation workspace, use `exp/FastWAM/fastwam_pillow_100k.yaml` with
`launch_inference.sh --dry-run` first. The example now uses this submodule's `.venv`
and `deployment_assets/`, provisioned by the uv deployment guide. `UV_NO_SYNC=1`
prevents launch-time changes to that environment. Large linked weights still need
the declared shared-storage mount or materialization when transferring machines.

Standalone invocation (set these paths for the target machine):

```bash
export PYTHONPATH=/path/to/openarm-eval-workspace/packages/openarm-policy-runtime/src:$PWD/src
export DIFFSYNTH_SKIP_DOWNLOAD=true
python open_eval/policy_server.py \
  --run-dir /path/to/training-run \
  --checkpoint-file /path/to/step_100000.pt \
  --model-base-path /path/to/base-model-cache \
  --text-cache-dir /path/to/text_embeds \
  --local-server --socket-path /dev/shm/fastwam-policy.socket \
  --denoising-steps 10
```

Required deployment assets are the weight-only checkpoint, the run's resolved
`config.yaml` and `dataset_stats.json`, the referenced Wan VAE/base-model cache,
and cached T5 embeddings for the instructions used. Full optimizer states and
the training dataset are not used by this server. `--model-base-path` and
`--text-cache-dir` relocate assets without modifying saved configs.
Keep source RGB resolutions: head left `720x1280`, wrists `600x960`; the backend
rejects missing/wrong-size views instead of silently changing the crop geometry.

New instructions need a matching cached T5 embedding; missing prompts fail
explicitly. Prepare them with the existing `scripts/precompute_text_embeds.py`
and `+override_instruction='...'` before serving. `--compile-action-infer` opts
into the upstream action-inference compiler; it is off in the validated baseline.
Metadata `denoising_steps` changes the step count for subsequent calls.

`--transport dora` uses `dora_openarm_local_policy_server.dora_runner`. The model environment
must separately provide a Dora version compatible with the workspace; default
socket mode does not import Dora. Do not merge Torch/JAX/model environments.
The Python 3.10 deployment profile's optional SDK is Dora 0.5.0, not the current
workspace's Dora 1.0.1. Use Socket mode for that workspace; direct Dora 1.0.1
requires a separately validated Python 3.11+ model environment.
Optional `--warmup-steps N --warmup-sample observation.npz` runs recorded inputs
before publishing readiness and discards their actions. Warmup does not consume
the first real action/reset marker. `--seed` fixes inference noise for comparisons.

## Executor-aligned RTC

Set `policy.args.rtc-source: executor` in the example YAML; use `none` for native
ordinary inference. The dataflow must connect `actions-executor/execution_plan`
to `policy-server/execution_plan`. It already does so at the pinned eval revision.
Feedback describes the adopted pre-filter command plan, not measured motor motion.
The caller handles the single pending handoff and stale attempt rejection.

At observation time `t0`, inference start `ts`, action interval `dt`, measured
latency `D` and margin `M`, freeze `F = ceil((max(0, ts-t0) + D + M)/dt)` steps.
Warmup initializes latency; executor receipt feedback updates an EWMA once per
sample. If `F >= H`, return a prefill/skip instead of an unusable timed chunk.
For fresh observations, a discarded inference probe at most once every five
seconds can replace a stale oversized latency estimate; it never emits actions.
Align the absolute plan to `t0 + i*dt`; a just-preceding observation can use one
retained previous plan. Completed plans hold their last target, as in the executor.
The backend returns timing and `based_on_chunk_id` in `Prediction.execution`.
Bootstrap starts at zero; subsequent caller windows begin at `F`.

The absolute prior is rebased to the current raw state through training's relative
arm transform; grippers stay absolute. Apply the checkpoint's affine action
normalization without its training-only `[-5,5]` clip: clipping a rebased prior
would change frozen absolute targets. Normal training/state processing is unchanged.
This inverse codec is not a robot safety clamp; actuator limits remain separate.

In the original FastWAM action sampler, sigma decreases from one to zero and
velocity is `noise - clean_action`. The default `--rtc-mode inpaint` uses the
same initial Gaussian noise `eps`:

```text
anchor_next = (1 - sigma_next) * normalized_prior + sigma_next * eps
proposal = native_scheduler.step(velocity, native_delta, latent)
latent_next = (1 - update_weight) * anchor_next + update_weight * proposal
```

Alternatively, `--rtc-mode clean` uses an N1.7-style warm start: initialize all
positions with weight below one from the clean normalized prior, leave free
positions as noise, and multiply each predicted velocity by its update weight.
It does not re-noise or project onto the prior after each step; the original
noise schedule and model timesteps are unchanged. These modes are OpenArm
inference adaptations, not training changes.

`--rtc-mode guided` instead applies the VJP-guided correction from
[Physical Intelligence's reference](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py).
With FastWAM's decreasing noise time `sigma` and velocity `v = noise - clean`:

```text
clean_estimate = x - sigma * v(x)
residual = (normalized_prior - clean_estimate) * (1 - update_weight)
correction = J(clean_estimate, x).T @ stop_gradient(residual)
gain = min((sigma**2 + (1-sigma)**2) / (sigma*(1-sigma)), max_guidance_weight)
guided_velocity = v - gain * correction
```

The gain is capped at the endpoints too. `--rtc-max-guidance-weight` defaults to
10; zero disables guidance. Input gradients are enabled **before** the denoiser
forward, so this includes the denoiser Jacobian and can affect unconstrained tail
positions through attention coupling. It is not an identity-Jacobian shortcut.
Video/VAE/context preparation and cached video K/V remain outside autograd; only
the current action denoising step is differentiated. Model parameter gradients
are not accumulated, and each step releases its graph.

Guided mode uses the existing prefix/ramp layout, with consistency weights
`1 - update_weight`; this retains our zero-update first ramp point. It is a soft
constraint: neither intermediate nor final prefix values are forcibly copied
from the prior. Existing `inpaint` and `clean` keep their exact frozen endpoints.
Keep `compile-action-infer: false` for guided mode; the current compiled/CUDA-graph
path is not supported for VJP. Use `torch.no_grad()`, not an outer
`torch.inference_mode()`, when calling guided sampling directly.

Every denoising step applies the selected constraint, not just the final decoded result.
Weights are zero in the frozen prefix, start at zero at takeover and ramp to the
free region's weight one. `rtc-ramp-rate: 0` is linear; positive rates use a
normalized exponential. Inpaint/clean frozen endpoints are retained in FP32.
These are inference-time adaptations, not training-time RTC or a guarantee of
physical continuity or task success. Guided VJP adds backward-pass latency, which
must be measured along with the available action horizon before robot use.
The socket smoke helper accepts `--rtc --rtc-mode guided`; it reports prefix
error without applying the hard-freeze equality assertion used by the other modes.
The current adapter supports the original FastWAM only, not overridden Joint/IDM
samplers. Ordinary no-prior sampling and its RNG sequence are unchanged.

`rtc-margin-ms`, `rtc-ramp-steps`, `rtc-ramp-rate`, `rtc-max-lateness-ms` configure
the model algorithm. `infer-hz`, `action-window-start/size`, reset-gap and chunk
logging remain caller settings in the YAML, not server CLI arguments. Resets and
disconnect discard the model's plan cache; clock alignment assumes a shared host.

## Experimental TRT video prefill

By default, `--trt-engine-dir DIR` replaces only the video expert's K/V prefill.
VAE encoding, action denoising, and the full guided RTC input VJP remain in
PyTorch unless action engines are explicitly enabled below. An ordinary TRT
forward engine is not a replacement for the guided action backward pass.
This option is off by default and cannot be combined with `compile-action-infer`.
No RTC timing, window, prior, or guidance rules are changed.

Install the optional conversion dependencies in the model environment:

```bash
bash scripts/setup_openarm_inference.sh --extra trt --group test
```

Run offline, with the GPU free. No dataflow or actuator is started:

```bash
ASSETS=/path/to/downloaded/100000
OUT=/path/to/trt/fastwam-video-prefill
MODEL_ARGS=(
  --run-dir "$ASSETS/run" --checkpoint-file "$ASSETS/run/weights.pt"
  --model-base-path "$ASSETS/base_models" --text-cache-dir "$ASSETS/text_embeds"
  --warmup-sample "$ASSETS/warmup/observation.npz"
  --denoising-steps 10 --torch-num-threads 2
)
for stage in export build verify; do
  taskset -c 0-7 .venv/bin/python scripts/convert_openarm_trt.py "$stage" \
    --output-dir "$OUT" "${MODEL_ARGS[@]}" || break
done
```

The BF16 engine has fixed shapes captured from the recorded observation. Export
uses real-valued FP32 RoPE instead of complex128, so it is not assumed bitwise
equivalent. `verification.json` records K/V errors, decoded arm/gripper group
relative L2, and full guided `policy.predict` latency with identical observation,
prior and seed. The action-group check uses the executable window (indices
16 onward); full-chunk errors are reported separately. The script rejects
non-finite outputs or action-group errors over 2%. This is a recorded-input
check, not a robot/task-success validation.
Do not enable the YAML option until the real-weight GPU comparison passes.

Keep engines outside the downloaded asset bundle. A new checkpoint or image/
context layout needs a new export; engines are built for the local GPU/TRT version.
There is no startup rehash of multi-gigabyte weights. Fresh output tensors are
kept alive by action autograd; TRT never overwrites a saved guided-VJP input.

Local check on RTX 5090 / TRT 10.15.1.29 (2026-10-11): 10 denoising steps,
Torch threads 2, CPU affinity 0-7, one recorded observation, 5 warmup + 30 timed
calls per variant. Mean full guided prediction was 365.1 ms native vs 351.0 ms
with video TRT (3.9% reduction); P95 was 378.2 vs 353.1 ms. Executable-window
relative L2 was at most 0.0693% for an arm and 0.1936% for a gripper. This is
not live dataflow latency or a demonstration that the 32-point RTC horizon no
longer runs out. Action-side VJP cost remains. Workspace experiment:
`exp/FastWAM/fastwam_pillow_100k_guided_trt.yaml`; the native YAML is unchanged.
The private socket smoke also passed with TRT, including warmup, input release,
reset and a simulated executor-prior handoff (guided call 347.7 ms). No robot
was connected. Artifacts and reports on this host are in
`/hdd_data/hilab/trt/fastwam-pillow-100k-guided-video-bf16/`.

## Action forward and guided TRT

`--trt-action` defaults to `none`, preserving the video-only deployment. With the
same `--trt-engine-dir`:

- `forward` loads `action_forward.engine` for ordinary, inpaint and clean sampling.
- `guided` additionally loads `action_guided.engine` for guided sampling; ordinary
  bootstrap/reset calls still use the smaller forward engine.

The guided engine returns velocity and the full input VJP of the clean estimate,
including cross-token derivatives. Forward intermediates are part of the same
graph. It does not run a second PyTorch forward/backward or substitute an identity
Jacobian. Prior, freeze/ramp weights, sigma, time features, context and video K/V
are engine inputs, not values fixed to the export sample. The existing guidance
cap and Euler/projection updates remain in Torch. VAE also remains in Torch.
`forward` is rejected for guided RTC, and both action modes require
`compile-action-infer: false`.

Conversion uses Torch 2.7 `make_fx` and ATen backward decompositions, with math
SDPA so backward is exportable. LayerNorm statistics retain FP32 opmath on CUDA.
This changes numerical kernels, not the VJP definition; validate decoded actions
as well as early/mid/late velocity and correction outputs.

Place or symlink the matching `video_prefill.engine` in the output directory,
then reuse the `MODEL_ARGS` from the video example:

```bash
for stage in export build verify; do
  taskset -c 0-7 .venv/bin/python scripts/convert_openarm_action_trt.py "$stage" \
    --output-dir "$OUT" "${MODEL_ARGS[@]}" || break
done
```

This builds both engines. `--components forward` or `--components guided` selects
an individual export/build. Guided deployment requires both action engines.
Reports are `action.manifest.json` and `action.verification.json`; the latter
compares ordinary/inpaint/clean/guided decoded actions to native Torch, using the
same seed, observation and prior. No robot nodes are started by these tools.

RTX 5090 check (2026-10-11, 10 steps, Torch threads 2, P cores 0-7,
5 warmup + 30 timed calls, recorded observation):

| Sampling | Native mean | Video + action TRT mean |
| --- | ---: | ---: |
| Ordinary | 174.2 ms | 54.8 ms |
| Inpaint | 176.2 ms | 55.4 ms |
| Clean | 175.4 ms | 55.2 ms |
| Guided | 360.4 ms | 90.1 ms |

Decoded arm/gripper group relative L2 was below 0.5% in these comparisons.
Additional checks passed with a 4-step freeze, and with 6 denoising steps,
3-step freeze, linear 8-step ramp and guidance cap 4. These checks prohibited
`torch.autograd.grad` at runtime and confirmed zero fallback backward calls.
This does not establish live control latency or task success.

Workspace configs (native/video-only configs remain unchanged):

- `exp/FastWAM/fastwam_pillow_100k_action_trt.yaml`: ordinary, executor blend.
- `exp/FastWAM/fastwam_pillow_100k_guided_action_trt.yaml`: guided, executor switch.

Engines and reports on this host:
`/hdd_data/hilab/trt/fastwam-pillow-100k-action-bf16/`.
The video engine is a symlink to the previously verified video-only directory.
Private socket verification also passed: ordinary/reset calls were about 55 ms,
the guided call was 91.9 ms, and ping, SHM release, simulated executor handoff
and shutdown succeeded. The physical dataflow was not started.

## Validation

CPU tests (runtime and local policy node source directories on PYTHONPATH):

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest scripts.test_openarm_runtime scripts.test_openarm_rtc_model \
    scripts.test_openarm_deployment scripts.test_openarm_trt -v
```

`scripts/check_openarm_runtime.py` launches a temporary socket server, uses a
recorded NPZ observation, checks full SHM predictions, input release and reset,
then stops the server. Add `--rtc` to simulate executor feedback and check the
decoded frozen prefix against its absolute prior. Use a new output directory and
an explicitly assigned free GPU; it never
launches Dora or a robot driver. Its outputs contain local observation/action
records and should not be committed. `artifacts/` is ignored for this reason.

Historical 2026-10-02 smoke, before the ModelSession migration: step 100k loaded
strictly on A100 80GB GPU 0; Arrow/SHM max action
difference was 0 with seed 42. After two warmups, 10-step policy calls took
approximately 508-519 ms and one 4-step call 246 ms. These are a few smoke samples,
not p95/throughput or task-success benchmarks. Playback is 30 Hz; `infer-hz=10`
is only a rate cap and does not make inference run at 10 Hz. Full robot evaluation
and direct Dora execution with this backend remain untested.

2026-10-09 migration: 22 CPU tests pass (10 protocol/timeline, 12 sampler/codec),
including rebase outside the clipping range, absolute grippers, frozen/ramp/free
regions, nonlinear schedules and unchanged ordinary sampling/RNG. The compiled
interface test uses a mock, not GPU compilation. All eight local GPUs were busy;
no GPU checkpoint, RTC latency or physical-robot validation was run for this revision.

Training scripts now locate the repo relatively. Set `OPENARM_DATA_ROOT`,
`DIFFSYNTH_MODEL_BASE_PATH`, `UV_PROJECT_ENVIRONMENT` and `OUTPUT_DIR` as needed;
`OPENARM_BASE_MODEL_SOURCE` relocates the optional DreamZero cache import.
The lock snapshot retains the trained package versions; its editable source is
now `-e .`, not the old `/workspace/FastWAM` checkout. CUDA-specific packages need
the PyTorch CUDA 12.8 wheel index when provisioning a fresh environment.
