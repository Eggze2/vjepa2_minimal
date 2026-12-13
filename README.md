# V-JEPA 2 and visual planning with Franka

Run a Franka Panda pick-and-place experiment in MuJoCo using the released V-JEPA 2-AC weights. The local PyTorch package implements the ViT-g/16 encoder, masked prediction, action-conditioned (AC) prediction and cross-entropy method (CEM) planning. The demo uses these modules directly. [Paper](https://arxiv.org/abs/2506.09985) · [Meta reference implementation](https://github.com/facebookresearch/vjepa2) · [Source guide](#source-guide) · [Training](#train-both-stages)

## Franka demo

**Trial A at 1× simulation speed** · 20 fps · 11.45 s · [Download the original MP4](docs/media/pick-place.mp4?raw=true)

![Franka Panda grasps the red cube, lifts it, moves it to the green target, releases it and retracts. The side panel shows simulation time, control source and placement error.](docs/media/pick-place.webp)

The preview shows all 229 frames, from the initial pose until the cube settles **0.475 mm** from the target center. [Compare trial results](#acceptance-results)

**What the model controls.** Given a camera image, a goal image and the measured hand state, CEM compares the visual consequences of candidate motions. It selects signed Z movements during lifting and signed Y movements during transport. The task code supplies the stage goals and known cube coordinates. Geometry and gripper controllers handle approach, grasp, residual XY alignment, placement, release and retraction. The simulation scores the settled cube after release.

## Deploy from a clean machine

Follow steps 1–6 in order using **Bash on Ubuntu 24.04 x86-64**. Use one terminal after any driver reboot. The demo runs headless, writes a video and requires **CUDA**. An 8 GB RTX 2070 was used for FP16 inference. Reserve about 35 GB of free disk space for the Python environment, package cache, source checkpoint and converted weights. The training instructions are optional.

### 1. Install system dependencies and check the GPU

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git ffmpeg fonts-dejavu-core \
  libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglfw3 libglib2.0-0t64
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264
ffprobe -version | head -n 1
nvidia-smi
```

If the machine has no working NVIDIA driver, follow the [Ubuntu NVIDIA driver guide](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/) and reboot. **Skip this block** if a compatible driver is already working.

```bash
sudo apt-get install -y ubuntu-drivers-common
sudo ubuntu-drivers install
sudo reboot
```

After logging back in, check `nvidia-smi` again. The locked Linux wheels supply the CUDA 12.8 runtime, so the host needs a compatible NVIDIA driver. There is no separate CUDA toolkit build step. [PyTorch binaries](https://pytorch.org/get-started/previous-versions/)

### 2. Install uv, clone the branch and create the environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
mkdir -p "$HOME/projects"
cd "$HOME/projects"
git clone --branch franka_demo --single-branch https://github.com/Eggze2/vjepa2_minimal.git
cd vjepa2_minimal
uv python install 3.12
uv --no-config sync --locked --python 3.12 --all-extras
```

[uv](https://docs.astral.sh/uv/getting-started/installation/) creates `.venv` and installs the project, PyTorch 2.9.1, MuJoCo 4.1.0, video support and tests from [uv.lock](uv.lock). The sync command ignores local uv configuration files and uses the public PyPI lock. All later commands use `uv run --no-sync` to reuse this environment with all extras installed. Run the sync command again after a lockfile change. [uv project workflow](https://docs.astral.sh/uv/guides/projects/)

### 3. Set the runtime paths and fetch the Panda assets

Run every remaining block **from the repository root**. Keep downloaded assets and generated outputs under the ignored `runs/` directory. The following settings select Mesa software EGL for headless rendering while PyTorch uses the NVIDIA GPU.

```bash
mkdir -p runs/assets
cat > runs/env.sh <<'BASH'
export MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
MUJOCO_EGL_DEVICE_ID="$(PYOPENGL_PLATFORM=egl uv run --no-sync python - <<'PY'
from mujoco.egl import egl_ext
from OpenGL.EGL import EGL_EXTENSIONS
from OpenGL.EGL.EXT.device_query import eglQueryDeviceStringEXT

devices = egl_ext.eglQueryDevicesEXT()
print(next(i for i, d in enumerate(devices)
           if b"EGL_MESA_device_software" in eglQueryDeviceStringEXT(d, EGL_EXTENSIONS)))
PY
)"
export MUJOCO_EGL_DEVICE_ID
export PANDA_XML="$PWD/runs/assets/mujoco_menagerie/franka_emika_panda/panda.xml"
export VJEPA2_WEIGHTS="$PWD/runs/assets/official-vjepa2-ac"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
BASH
source runs/env.sh
```

Fetch only the [Panda XML, meshes and license](https://github.com/google-deepmind/mujoco_menagerie/tree/251ca9e84a27c49f133f9513dae878fa2d2f6f7d/franka_emika_panda) from the tested MuJoCo Menagerie revision. Run this block once in a new checkout.

```bash
menagerie="$PWD/runs/assets/mujoco_menagerie"
git init -q "$menagerie"
git -C "$menagerie" remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
git -C "$menagerie" sparse-checkout set --no-cone \
  /franka_emika_panda/panda.xml /franka_emika_panda/assets/ /franka_emika_panda/LICENSE
git -C "$menagerie" fetch --depth=1 --filter=blob:none origin \
  251ca9e84a27c49f133f9513dae878fa2d2f6f7d
git -C "$menagerie" checkout --detach FETCH_HEAD
test -s "$PANDA_XML"
```

### 4. Verify CUDA and render one frame

```bash
uv run --no-sync python - <<'PY'
import torch
from franka_demo.physics import Scene
from importlib.metadata import version

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0))
print("MuJoCo", version("mujoco"))
scene = Scene(camera_azimuth=-45.0)
print("RGB", scene.rgb().shape, "state", scene.state().shape)
scene.close()
PY
```

Check for your GPU name, MuJoCo 4.1.0, `RGB (256, 256, 3)` and `state (7,)`. If CUDA initialization fails, check the driver with `nvidia-smi`. For an EGL error, check the Mesa packages from step 1 and run `source runs/env.sh` again before starting Python.

### 5. Download and convert the official weights

The [Meta V-JEPA 2-AC checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt) is about 11.76 GB. The download can resume by rerunning the curl command after an interruption. Only load checkpoints from a trusted source.

```bash
curl -fL --retry 3 -C - -o runs/assets/vjepa2-ac-vitg.pt \
  https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt
test "$(stat -c %s runs/assets/vjepa2-ac-vitg.pt)" -eq 11760743310
uv run --no-sync python examples/convert_meta_checkpoint.py \
  runs/assets/vjepa2-ac-vitg.pt --output "$VJEPA2_WEIGHTS"
(
  cd "$VJEPA2_WEIGHTS" && sha256sum -c - <<'SHA'
0eb651791601c6dd01d92039f847a27093bb9a5c43bcc04928e7106d43729125  encoder.fp16.safetensors
1a88d084e4aad51c100492967fad22beeac886bdcd752292c2747bfcb0355501  predictor.fp16.safetensors
SHA
)
```

The converter checks parameter names and shapes on CPU. Expect 484 encoder tensors and 300 predictor tensors. Both checksum lines should end in `OK`. Keep both converted files together in `$VJEPA2_WEIGHTS`. You can skip the download and conversion on subsequent runs.

### 6. Run and score the three trials

```bash
uv run --no-sync franka-demo --suite --out runs/franka --video
for trial in A B C; do
  uv run --no-sync python -m franka_demo.evaluate "runs/franka/$trial/trace.csv"
done
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 runs/franka/A/pick-place.mp4
```

Each trial uses a fixed start, goal and seed. Look for `"success": true` in **each** evaluation. The four checks cover bilateral lift, release with gripper clearance, stable table contact, and a final horizontal error of at most 20 mm. The independent scorer reads the recorded trajectory, so it can also be run later without loading the model.

| Output under `runs/franka/` | Contents |
|---|---|
| `A/pick-place.mp4` | Continuous 20 fps recording of trial A. In suite mode only A is recorded. |
| `A/summary.json`, `B/summary.json`, `C/summary.json` | Success checks, final error in millimetres, stage stops, timing and peak CUDA memory. |
| `{A,B,C}/actions.jsonl` | Per-action controller, before/after state and, for CEM actions, candidates and energies. |
| `{A,B,C}/trace.csv` | Per-frame poses, contacts, velocities and controller attribution. |

### Run again or choose a new target

In a fresh terminal restore the runtime variables first. Change the checkout path if you cloned elsewhere. Use a new output directory to keep the previous run. Source and target XY coordinates are in metres in the robot base frame.

```bash
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/projects/vjepa2_minimal"
source runs/env.sh
uv run --no-sync franka-demo --source 0.49 -0.09 --target 0.49 0.09 \
  --seed 74101 --out runs/custom --video
uv run --no-sync python -m franka_demo.evaluate runs/custom/trace.csv
```

To run the regression tests from the same checkout, use the following command.

```bash
uv run --no-sync python -m pytest -q
```

## Source guide

| Component | Implementation | Data flow |
|---|---|---|
| Video and trajectories | [Data formats and loaders](src/vjepa2/data/README.md) | Extract consecutive windows from individual videos or robot episodes. Robot windows include RGB observations, measured end-effector states, and the commands issued between observations. |
| Vision encoder | [VisionEncoder](src/vjepa2/models/vision_encoder.py) | The encoder divides 256 x 256 images into 16 x 16 patches and uses tubelets spanning two frames. ViT-g/16 has 40 layers, 22 attention heads, and 1,408-dimensional features. During pretraining the student encoder receives only the visible tubelets. |
| Video pretraining | [MaskedPretraining](src/vjepa2/training/pretrain.py) · [MaskedFeaturePredictor](src/vjepa2/models/masked_feature_predictor.py) | A 12-layer, 384-dimensional predictor uses visible features to predict teacher features under two sets of spatiotemporal masks. The loss is patchwise L1. The teacher encodes the full video and its parameters follow an exponential moving average (EMA) of the student after each update. |
| AC post-training | [ActionConditionedTraining](src/vjepa2/training/action_conditioned.py) · [ActionConditionedPredictor](src/vjepa2/models/action_conditioned_predictor.py) | The frozen video encoder processes each frame independently. A 24-layer, 1,024-dimensional predictor reads the action, end-effector state, and image patch features at each step. Attention is limited to the current and preceding steps. Training adds the one-step teacher-forcing loss and a two-step autoregressive loss. |
| Training and checkpoints | [Training CLI](src/vjepa2/training/cli.py) · [Optimization and resume](src/vjepa2/training/engine.py) · [Weight export](src/vjepa2/checkpoints.py) | The optimizer updates only trainable parameters. Each epoch ends with validation and a checkpoint. Pretraining exports the EMA encoder. AC training exports weights that the planner can load directly. |
| Goal-image planning | [VJEPA2AC](src/vjepa2/world_model.py) · [Cross-entropy method and goal energy](src/vjepa2/planning.py) | Encode the current and goal images separately, predict the final patch features for each candidate action sequence, and rank candidates by mean patchwise L1 distance to the goal. Execute the first action and observe the scene again. |
| MuJoCo pick and place | [Task stages](src/franka_demo/run.py) · [Visual planner](src/franka_demo/controller.py) · [Physics](src/franka_demo/physics.py) · [Evaluation](src/franka_demo/evaluate.py) | The model chooses Z displacements during lifting and Y displacements during transport. Geometry and gripper controllers handle the approach, gripper closure, remaining XY alignment, placement, and retraction. |

## Train both stages

The [ViT-g/16 configuration](configs/vitg16.toml) uses 16-frame clips for pretraining and 8 observations for AC. Each epoch covers the windows in the training manifest. The Meta recipe also mixes sources, fixes updates per epoch and schedules multiple resolutions. The included simulation data is useful for exercising the training code. The published pick-and-place results use Meta's released weights.

### Check the training pipeline on CPU

This optional check keeps the full network dimensions. Allow roughly 32 GiB of available host RAM and 35 GB of additional disk space for the two sets of checkpoints and exports. Start after step 4, with `runs/env.sh` sourced. One training trajectory and one validation trajectory supply a single window each because the stride exceeds their length. The temporary configuration uses FP32, batch size one and one warmup epoch, so each stage takes one nonzero learning-rate step. Use a fresh `runs/check` directory for this check.

```bash
uv run --no-sync python examples/prepare_franka_data.py --episodes 2 --out runs/check/data
sed -E 's/^window_stride = .*/window_stride = 32/; s/^(batch_size|epochs|warmup_epochs) = .*/\1 = 1/; s/^precision = .*/precision = "float32"/' \
  configs/vitg16.toml > runs/check/one-step.toml
check_args=(--device cpu --config runs/check/one-step.toml \
  --train runs/check/data/train.jsonl --val runs/check/data/val.jsonl)
OMP_NUM_THREADS=8 uv run --no-sync vjepa2-train pretrain "${check_args[@]}" \
  --output runs/check/pretrain
OMP_NUM_THREADS=8 uv run --no-sync vjepa2-train ac "${check_args[@]}" \
  --encoder runs/check/pretrain/target_encoder.safetensors --output runs/check/ac
```

Check for `"optimizer_steps": 1` in each stage and a validation loss. The second stage imports the first stage's EMA teacher. The result exercises training and export. A useful controller requires substantially more data and optimization.

### Prepare training data

To generate a larger example with the same Panda scene and separate train/validation manifests, run the collector from the repository root.

```bash
uv run --no-sync python examples/prepare_franka_data.py --out runs/data --episodes 12
wc -l runs/data/{train,val}.jsonl
```

For your own data, split by complete recording. Pretraining needs video alone. AC needs `N` frames, `N` measured seven-dimensional hand states and `N-1` seven-dimensional commands between consecutive observations. Paths in each JSONL file are relative to that manifest. The loader uses adjacent frames. The collector issues one command every 0.4 simulated seconds. For the reference recipe, align the observations, states and actions to 4 Hz before loading. See [file formats and action coordinates](src/vjepa2/data/README.md).

### Train on a suitable GPU host

The default configuration uses BF16, batch sizes of 24 and 8 per GPU, and 800 and 315 epochs respectively. These settings require substantially more GPU memory and compute than the RTX 2070 demo. Choose **either** the single-process commands or the distributed commands. The first stage exports the EMA teacher at its original precision. The second freezes that encoder and trains the AC predictor. You can also start AC directly with `--encoder "$VJEPA2_WEIGHTS"` after step 5.

```bash
uv run --no-sync vjepa2-train pretrain --config configs/vitg16.toml \
  --train runs/data/train.jsonl --val runs/data/val.jsonl --output runs/pretrain

uv run --no-sync vjepa2-train ac --config configs/vitg16.toml \
  --encoder runs/pretrain/target_encoder.safetensors \
  --train runs/data/train.jsonl --val runs/data/val.jsonl --output runs/ac
```

For a single host with four GPUs, use one DDP process per GPU. Each process reads the shared manifests. DDP synchronizes gradients, the training sampler pads windows evenly, and validation counts each window once. Each GPU holds a model replica.

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m vjepa2.training.cli pretrain \
  --config configs/vitg16.toml --train runs/data/train.jsonl \
  --val runs/data/val.jsonl --output runs/pretrain

uv run --no-sync torchrun --standalone --nproc-per-node=4 -m vjepa2.training.cli ac \
  --config configs/vitg16.toml --encoder runs/pretrain/target_encoder.safetensors \
  --train runs/data/train.jsonl --val runs/data/val.jsonl --output runs/ac
```

### Resume training and evaluate an export

At each epoch boundary `last.pt` saves the model, AdamW optimizer, scaler, random number states and history. After an interruption append `--resume` to the original command, preserving the stage, output directory, manifests, configuration, seed and process count. For example, to continue single-process AC training from `runs/ac/last.pt`, run the following command.

```bash
uv run --no-sync vjepa2-train ac --resume --config configs/vitg16.toml \
  --train runs/data/train.jsonl --val runs/data/val.jsonl --output runs/ac
```

At completion, `metrics.json` contains training and validation losses per epoch. AC metrics separate teacher forcing from autoregressive rollout. The exported `vjepa2_ac.safetensors` bundles the frozen encoder, trained predictor and architecture metadata. To evaluate that export with the same trial suite, run the following command.

```bash
uv run --no-sync franka-demo --weights runs/ac/vjepa2_ac.safetensors \
  --suite --out runs/trained-franka --video
```

## Acceptance results

The locked uv environment completed all three fixed trials on an RTX 2070 with MuJoCo 4.1.0 and the released AC weights. Each trial ran once. The figures below describe these three starting conditions. They do not measure success on arbitrary positions. See `simulation.uv_locked_cli` in the [acceptance report](reports/acceptance.json) for the recorded checks and trace hashes. Older runs used different environments and are listed separately.

| Trial | Seed | Result | Final XY error after settling |
|---|---:|---|---:|
| A | 74101 | Pass | 0.475 mm |
| B | 74102 | Pass | 0.170 mm |
| C | 74103 | Pass | 0.876 mm |

The full-size training CLI ran both stages in sequence on CPU. Video pretraining used 16 frames and AC post-training used 8. Each stage performed one FP32 AdamW update and ran validation on a separate trajectory. AC training loaded the EMA encoder exported by the first stage. After reloading all 784 tensors from the final export, the model predicted the effect of an action. This training check covered parameter updates, transfer between stages, and inference from the export. The pick-and-place results above used the official released weights. Distributed checkpoint recovery was tested separately with two CPU processes using Gloo.
