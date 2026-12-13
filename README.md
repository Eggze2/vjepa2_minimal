# V-JEPA 2 and visual planning with Franka

This repository implements V-JEPA 2 video pretraining, action-conditioned (AC) prediction and visual model predictive control (MPC). The MuJoCo experiment uses the full ViT-g/16 and the released V-JEPA 2-AC weights. [Paper](https://arxiv.org/abs/2506.09985) · [Meta reference](https://github.com/facebookresearch/vjepa2) · [Deployment](#deploy-from-a-clean-machine) · [Source guide](#source-guide) · [Training](#train-both-stages)

## Franka demo

**13 December 2026 · 2 of 100 trials scored.** These are the first two trials in [registration order](reports/study/manifest.json). Independent carry was in progress at the cutoff. The snapshot contains no completed pick-and-place trial.

| Reach · 4 decisions | Tabletop grasp · 8 decisions |
|:---:|:---:|
| [![Reach trial at simulation speed](docs/media/01-box-reach.webp)](reports/study/trials/01-box-reach/simulation.mp4) | [![Tabletop contact trial at simulation speed](docs/media/01-box-grasp.webp)](reports/study/trials/01-box-grasp/simulation.mp4) |
| TCP error fell from 98.62 to **14.59 mm** in 3D. | Both fingers remained in contact during the last 0.5 s. Relative drift was **0.70 mm**. |
| [Wall clock · 406.18 s](reports/study/trials/01-box-reach/wall-clock.mp4) · [Score](reports/study/trials/01-box-reach/summary.json) | [Wall clock · 803.33 s](reports/study/trials/01-box-grasp/wall-clock.mp4) · [Score](reports/study/trials/01-box-grasp/summary.json) |

The previews show all frames at **1× simulation speed**. Physics pauses during inference. The elapsed-time recordings above hold the latest observation during each planning call, about 100 seconds on the RTX 2070.

The box stayed supported by the table throughout the final half-second. The 500 Hz replay measured a mean table normal load of **42.75 N** for an 80 g box. This suggests substantial downward pressure. Passing the contact check leaves the ability to lift and transfer the box unproven.

[Snapshot and CPU verification](reports/study/README.md) · [Trial scores](reports/study/results.csv) · [Commands and measured displacements](reports/study/decisions.csv) · [Run the experiment](#deploy-from-a-clean-machine)

### What the planner controls

The [registered evaluation](#registered-evaluation) runs the released V-JEPA 2-AC model on a simulated Panda arm with a **Robotiq 2F-85**. The first layout uses these offline grasp images as planning inputs.

| Box | Hollow cup | Cube |
|:---:|:---:|:---:|
| ![Box grasp reference](docs/media/reference-box.png) | ![Cup grasp reference](docs/media/reference-cup.png) | ![Cube grasp reference](docs/media/reference-cube.png) |

**Decision boundary.** At every step the planner receives a 256 × 256 camera image, a pre-encoded RGB goal and the measured seven-dimensional hand state. It has no scene handle, object coordinates, contact flags, task label or phase-specific action masks. The same planner chooses XYZ translation and gripper change throughout. The robot maintains a downward orientation and tracks the command using inverse kinematics and joint position control. Each object is a free body. Contact, object pose and target coordinates go to the observer and offline scorer.

The task supplies pre-recorded images and a fixed number of decisions per image. This is a goal-conditioned experiment with human-specified subgoals. Independent grasp uses one image for all eight decisions. Full placement uses three images over 18 decisions. The independent carry test starts with an object already held. See [the experimental protocol](#experimental-protocol) for the reset and scoring rules.

## Deploy from a clean machine

Follow steps 1–6 in order using **Bash on Ubuntu 24.04 x86-64**. Use one terminal after any driver reboot. The demo runs headless, writes a video and requires **CUDA**. An 8 GB RTX 2070 was used for FP16 inference. Reserve about 35 GB of free disk space for the Python environment, package cache, source checkpoint and converted weights. The training instructions are optional.

### 1. Install system dependencies and check the GPU

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git gzip diffutils ffmpeg fonts-dejavu-core \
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

### 2. Install uv and create the environment

Install uv and create a projects directory.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
mkdir -p "$HOME/projects"
```

Clone the experiment branch. If you already have this revision locally, change to its project root.

```bash
cd "$HOME/projects"
git clone --branch franka_demo --single-branch https://github.com/Eggze2/vjepa2_minimal.git
cd vjepa2_minimal
```

Create the environment in the selected project root.

```bash
unset PYTHONPATH
uv python install 3.12
uv --no-config sync --locked --python 3.12 --all-extras
```

[uv](https://docs.astral.sh/uv/getting-started/installation/) creates `.venv` and installs the project, PyTorch 2.9.1, MuJoCo 4.1.0, video support and tests from [uv.lock](uv.lock). The sync command ignores local uv configuration files and uses the public PyPI lock. All later commands use `uv run --no-sync` to reuse this environment with all extras installed. Run the sync command again after a lockfile change. [uv project workflow](https://docs.astral.sh/uv/guides/projects/)

### 3. Set the runtime paths and fetch the robot assets

Run every remaining block **from the repository root**. Keep downloaded assets and generated outputs under the ignored `runs/` directory. The following settings select Mesa software EGL for headless rendering while PyTorch uses the NVIDIA GPU.

```bash
mkdir -p runs/assets
cat > runs/env.sh <<'BASH'
unset PYTHONPATH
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
export ROBOTIQ_XML="$PWD/runs/assets/mujoco_menagerie/robotiq_2f85/2f85.xml"
export VJEPA2_WEIGHTS="$PWD/runs/assets/official-vjepa2-ac"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
BASH
source runs/env.sh
```

Fetch the [Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/251ca9e84a27c49f133f9513dae878fa2d2f6f7d/robotiq_2f85) and [Panda XML, meshes and license](https://github.com/google-deepmind/mujoco_menagerie/tree/251ca9e84a27c49f133f9513dae878fa2d2f6f7d/franka_emika_panda) from the tested MuJoCo Menagerie revision. Run this block once in a new checkout.

```bash
menagerie="$PWD/runs/assets/mujoco_menagerie"
git init -q "$menagerie"
git -C "$menagerie" remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
git -C "$menagerie" sparse-checkout set --no-cone \
  /franka_emika_panda/panda.xml /franka_emika_panda/assets/ /franka_emika_panda/LICENSE /robotiq_2f85/
git -C "$menagerie" fetch --depth=1 --filter=blob:none origin \
  251ca9e84a27c49f133f9513dae878fa2d2f6f7d
git -C "$menagerie" checkout --detach FETCH_HEAD
test -s "$PANDA_XML"
test -s "$ROBOTIQ_XML"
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
scene = Scene(camera_azimuth=-65.0, gripper="robotiq", kind="cup")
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

### 6. Prepare the registered goals and run one trial

Use the saved camera selection for the published study. Goal preparation runs on CPU and takes about a minute. It creates a new set of image goals and initial carry states. Keep this directory for the rest of the study. To repeat camera selection, follow [Prepare and measure](#prepare-and-measure) in a separate directory.

```bash
study=runs/study
mkdir -p "$study/camera"
cp reports/study/camera.json "$study/camera/selection.json"
uv run --no-sync python examples/record_goals.py --study "$study"
cmp reports/study/manifest.json "$study/manifest.json"
uv run --no-sync franka-demo --root "$study" --trial 01-box-reach
cat "$study/trials/01-box-reach/summary.json"
```

The comparison checks the full list of trials and SHA-256 digests of all 180 generated files. Different renderers or assets can change pixels. In that case, review the differences before comparing results with the published run. Inference uses the manifest generated for your local assets.

To run just one box placement, supply its identifier from the [manifest](reports/study/manifest.json). It takes 18 decisions, roughly 30 minutes at the measured planning speed. The task always starts with the object on the table.

```bash
uv run --no-sync franka-demo --root runs/study --trial 01-box-pick-place
```

Open `runs/study/index.html` locally. Expand a trial to see the goal, observations, scores and videos. Output paths are `runs/study/trials/<trial-name>/`. Each completed trial is skipped when the study resumes.

| File | What to inspect |
|---|---|
| `goal-*.png`, `obs-*.png`, `final.png` | Goal frames, actual inputs at each decision, and the final camera view. |
| `actions.jsonl` | State, candidate actions and visual costs per CEM round, issued mean, its predicted cost, and planning and cycle times. |
| `trace.csv` | Measurements on both clocks, including TCP, cube, finger contacts and velocities. Generic reach also requires the target XYZ from the manifest. The cube_* fields refer to the tracked object for all shapes. |
| `summary.json` | Task, layout, seed, search parameters, timings, minimum and final error, checks and success. |
| `simulation.mp4` | All simulated samples at 20 fps. Physics pauses during inference. |
| `wall-clock.mp4` | The latest available observer frame at each 50 ms of elapsed time. The wall clock advances during model computation. |
| `video_audit.json`, `preview.png` | Timing checks and hashes for both movies, plus three stills. |

## Load V-JEPA 2-AC (fixed) from JEPA-WMs

The [JEPA-WMs DROID checkpoint](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0#v-jepa-2-acfixed-baseline-model) takes one seven-dimensional action per frame and omits the hand-state token. The [converter](src/vjepa2/convert_jepa_wms.py) pairs this predictor with the ViT-g/16 pretraining encoder and saves both networks and their configuration in one FP16 file. The registered Franka study still uses the original weights from step 5.

After setup steps 1–2, run these commands from the project root. Allow about 23 GB for the two downloads and the export.

```bash
weights=runs/assets/jepa-wms
mkdir -p "$weights"
curl -fL --retry 3 -C - -o "$weights/vitg.pt" \
  https://dl.fbaipublicfiles.com/vjepa2/vitg.pt
curl -fL --retry 3 -C - -o "$weights/vjepa2_ac_droid.pth.tar" \
  https://dl.fbaipublicfiles.com/jepa-wms/droid_vj2ac_noprop.pth.tar
echo "c08425152bf3eee07641654511666c63b1111734432890883989ad2d9b3ba3a6  $weights/vjepa2_ac_droid.pth.tar" | sha256sum -c -
uv run --no-sync python -m vjepa2.convert_jepa_wms \
  --encoder "$weights/vitg.pt" \
  --predictor "$weights/vjepa2_ac_droid.pth.tar" \
  --output "$weights/vjepa2_ac.safetensors"
```

Load the export directly to predict one future patch grid from a single RGB frame and a seven-dimensional action. This CPU example uses a blank frame and a zero command to check the interface.

```bash
uv run --no-sync python - <<'PY'
import numpy as np
import torch
from vjepa2.world_model import VJEPA2AC

model = VJEPA2AC(device="cpu", weights="runs/assets/jepa-wms/vjepa2_ac.safetensors")
frame = np.zeros((256, 256, 3), dtype=np.uint8)
history = model.encode(frame)[:, None]
prediction = model.predict_history(history, torch.zeros(1, 1, 7))
print(prediction.shape)  # [1, 1, 256, 1408]
PY
```

## Registered evaluation

The [protocol](src/franka_demo/protocol.py) specifies ten different placements, initial hand positions and seeds. Each layout contributes one free-space reach plus grasp, carry and pick-and-place for **each** shape. That yields 100 trials, 1,120 planning calls and 8,960,000 scored samples before the extra measurement of the final mean. The registered trials all use the paper budget. At around 101 s per call on the tested RTX 2070, allow roughly 32 hours of computation, plus rendering and exports. Keep plenty of disk space for 200 videos and the candidate logs. Use the same terminal as in setup step 6 or source `runs/env.sh` again from the project root.

### Prepare and measure

These optional diagnostics repeat the measurements in a fresh directory, separate from the study in step 6. Mechanics, camera selection, representation tests and one-step search comparisons each have separate records. The registration command hashes the image goals and carry snapshots and writes the trial manifest before the manipulation evaluations.

```bash
source runs/env.sh
study=runs/diagnostics
uv run --no-sync python -m pytest -q
uv run --no-sync python examples/check_grippers.py --out "$study/mechanics"
uv run --no-sync python examples/select_camera.py --out "$study/camera"
uv run --no-sync python examples/record_goals.py --study "$study"
angle=$(uv run --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1]))["azimuth"])' "$study/camera/selection.json")
uv run --no-sync python examples/audit_interactions.py --camera "$angle" --out "$study/matched"
uv run --no-sync python examples/compare_search.py --study "$study"
sha256sum "$study/manifest.json"
```

### Run and review

To continue the study from step 6, run the following command. It processes all unscored trials in registration order. A fresh registration under `runs/diagnostics` can also serve as its own study root.

```bash
source runs/env.sh
uv run --no-sync franka-demo --root runs/study
```

The runner writes `runs/study/index.html`, `results.csv`, `results.json` and `status.json` after each decision. Refresh the local HTML to see trial details, measured errors and both video links as they become available. Intermediate videos can still be encoding on the CPU. A pending attempt is excluded from all success rates. Identical seeds pair independent grasp and placement starts. Observations from these shared starts are correlated.

To continue an interrupted batch, run the last command again after the previous process has stopped. Completed successes and failures stay in place. The runner archives partial directories under `interrupted/` and restarts the corresponding trial with its original seed. It cannot restore an interrupted video export from an anonymous temporary file. After the run, refresh the report or verify the stored evidence with the following commands.

```bash
uv run --no-sync franka-demo --root runs/study --report
uv run --no-sync python examples/analyze_study.py --root runs/study
uv run --no-sync python examples/verify_study.py --root runs/study
uv run --no-sync python examples/replay_contacts.py --root runs/study
```

[Failure analysis](examples/analyze_study.py) writes `findings.md` and `observations.json`. It distinguishes never reaching from moving back out of tolerance, missing contact from a transient grip, and lift failures from release or settling errors. [Verification](examples/verify_study.py) recomputes scores and checks CEM logs, reference image hashes, video hashes and the first four paired actions. Its `verification.json` explicitly lists unscored trials and pending exports. The [archived manifest](reports/study/manifest.json) records the settings and image hashes for the reported machine.

[Contact replay](examples/replay_contacts.py) executes logged actions in a separate MuJoCo process. It checks every recorded pose, contact flag and finger opening and writes supplementary 500 Hz measurements into `replay-500hz/`. The registered score uses the original 20 Hz trace.

### Reproduction choices

- The [paper, §4 and Appendix B](https://arxiv.org/html/2506.09985v1#A2.SS2) uses one goal for grasp and one for carry. Placement receives grasp, transport and release goals for 4, 10 and 4 decisions. Eight independent grasp decisions and the scoring rules below are local choices.
- The [published CEM code](https://github.com/facebookresearch/vjepa2/blob/main/notebooks/utils/mpc_utils.py#L94) clips each translation coordinate separately. We use 0.075 m from the [official example](https://github.com/facebookresearch/vjepa2/blob/main/notebooks/energy_landscape_example.ipynb). The largest diagonal step is about 0.130 m. A literal L1 ball of radius 0.075 m as named in the paper would give a different constraint. The reference utility's default of 0.05 m is included in the search comparison.
- One fixed camera viewpoint is used across the entire run. No intrinsics or extrinsics enter the model. The camera test selects the smallest mean 3D error on three separate reaches using the quick budget. The registered trials use different goal displacements, layouts or seeds.
- The Menagerie Robotiq 2F-85, mesh lighting, downward wrist, Cartesian motion via IK, simulated objects, workspace and time step differ from the physical laboratories. No fine-tuning, axis masking, scripted finger action or online use of contact information is involved. Human-specified images and schedules remain part of the task.
- All actions are relative to the measured pose and gripper joint fraction. An unchanged actuator setpoint and a zero measured-state delta can behave differently under load. The mechanics test checks both from identical held snapshots.

### Diagnostic measurements

The following measurements use the released weights on the local RTX 2070. They are separate from physical task successes. See the [camera records](reports/study/camera.json), [mechanics](reports/study/mechanics.json), [representation and prediction audit](reports/study/interaction.json) and [search replay](reports/study/search.json).

| Probe | Observation | Scope |
|---|---|---|
| Camera selection | Mean error 65.06, 64.07 and 60.55 mm at −30°, −45° and −65° | None of the nine quick-budget calibration reaches finished within 20 mm. The selected view is −65°. |
| Zero measured delta | Robotiq retained all three objects for 6.5 s. Panda lost bilateral contact in all three. | Scripted physical checks only. |
| Matched loaded and empty lifts | Mean encoded patch L1 of 0.275 across nine pairs | TCP positions differ by at most 0.131 mm and apertures by less than 0.001 mm. A feature difference alone cannot establish contact understanding. |
| Matched binary decisions | 54/54 on each translation axis, 56/90 on finger commands, 27/36 on lifts and 44/54 on transport | Two possible commands scored against each of the two rendered outcomes. These paired tests share states. |
| Candidate rankings | Mean Spearman correlation 0.658 and 13/45 exact top-choice agreements | 342 physical one-step replays, five starts in each of nine scenes. Both rankings use the same encoder. |

| One cube grasp decision | Mean action predicted L1 | Rendered L1 | Planning |
|---|---:|---:|---:|
| 64 × 3, 50 mm | 0.48525 | 0.50236 | 2.44 s |
| 64 × 3, 75 mm | 0.48412 | 0.49412 | 2.28 s |
| 256 × 5, 75 mm | 0.48323 | 0.49656 | 15.34 s |
| 800 × 10, 75 mm | 0.48302 | 0.49637 | 100.69 s |

The largest search lowered predicted cost without improving the rendered cost relative to the 75 mm quick search in this one state. This is evidence of a local ranking mismatch. It does not isolate a training deficiency in either network.


## Experimental protocol

The [offline recorder](examples/record_goals.py) makes goal images in a separate simulation using known positions. The planner receives only the RGB images of those goals. Only the independent carry task loads an integration snapshot to initialize a held object. Every complete placement starts with the gripper open and the object resting on the table.

Use the same MuJoCo version, Panda assets and software renderer for pixel comparisons. The schedules are fixed in advance. No contacts or geometry determine when to change goals, move the fingers, stop or retry.

| Task | RGB schedule in decisions | Success rule |
|---|---|---|
| `reach` | 4 with one target image | Final 3D tool center point (TCP) within 20 mm. |
| `grasp` | One grasp image for 8 steps | Start on table. Require contact on both sides for the final 0.5 s, with at most 5 mm of relative TCP-to-object drift. Report step 4 separately. This is a local contact criterion and does not demonstrate a lift. |
| `carry` | Carry 10 | Start held, finish held with at least 50 mm table clearance and at most 20 mm XY error. |
| `pick-place` | Grasp 4, carry 10, place 4 | Lift by at least 50 mm in bilateral grip, release, retract by at least 60 mm above the block, settle on the table and finish within 20 mm XY. |

Each decision permits ±75 mm along each axis, plus a continuous closedness change in [−0.75, 0.75]. Feasible deltas respect the [fixed workspace and finger limits](src/franka_demo/robot.py). A zero delta targets the current measured state, including finger spacing. The CEM mean uses a 0.25 finger deadband. The controller executes the refined mean for 0.65 seconds of simulation. After the last decision it holds the last target for 0.65 seconds for scoring. Bilateral grip requires simultaneous physical contacts at both fingers. Wide objects can be held at less than half closure. The final 0.5 seconds of a placement must remain released, on the table and within the [speed limits](src/franka_demo/evaluate.py).

Every registered trial uses 800 candidates per round, 10 rounds, 10 elites and a one-step horizon. The GPU scores candidates in batches of eight. These counts match the [reported search budget](https://arxiv.org/pdf/2506.09985v1#page=37). The smaller budgets in the diagnostic table are for camera selection and search comparisons only.

`plan_seconds` covers the current image encoding, search, scoring the mean and readback. `cycle_seconds` covers observation through motion, including logging the input image and rendering any video frames. Goal encoding is done once per goal before its first cycle. `wall_seconds` spans the first and last observer samples, including goal encoding, excluding model loading, scene initialization and offline movie export.

## Source guide

| Component | Implementation | Data flow |
|---|---|---|
| Video and trajectories | [Data formats and loaders](src/vjepa2/data/README.md) | Extract consecutive windows from individual videos or robot episodes. Robot windows include RGB observations, measured end-effector states, and the commands issued between observations. |
| Vision encoder | [VisionEncoder](src/vjepa2/models/vision_encoder.py) | The encoder divides 256 x 256 images into 16 x 16 patches and uses tubelets spanning two frames. ViT-g/16 has 40 layers, 22 attention heads, and 1,408-dimensional features. During pretraining the student encoder receives only the visible tubelets. |
| Video pretraining | [MaskedPretraining](src/vjepa2/training/pretrain.py) · [MaskedFeaturePredictor](src/vjepa2/models/masked_feature_predictor.py) | A 12-layer, 384-dimensional predictor uses visible features to predict teacher features under two sets of spatiotemporal masks. The loss is patchwise L1. The teacher encodes the full video and its parameters follow an exponential moving average (EMA) of the student after each update. |
| AC post-training | [ActionConditionedTraining](src/vjepa2/training/action_conditioned.py) · [ActionConditionedPredictor](src/vjepa2/models/action_conditioned_predictor.py) | The frozen video encoder processes each frame independently. A 24-layer, 1,024-dimensional predictor reads the action, end-effector state, and image patch features at each step. Attention is limited to the current and preceding steps. Training adds the one-step teacher-forcing loss and a two-step autoregressive loss. |
| Training and checkpoints | [Training CLI](src/vjepa2/training/cli.py) · [Optimization and resume](src/vjepa2/training/engine.py) · [Weight export](src/vjepa2/checkpoints.py) | The optimizer updates only trainable parameters. Each epoch ends with validation and a checkpoint. Pretraining exports the EMA encoder. AC training exports weights that the planner can load directly. |
| Goal-image planning | [VJEPA2AC](src/vjepa2/world_model.py) · [Cross-entropy method and goal energy](src/vjepa2/planning.py) | Encode the current and goal images separately, predict the final patch features for each candidate action sequence, and rank candidates by mean patchwise L1 distance to the goal. Execute the first action and observe the scene again. |
| Franka visual MPC | [Goals](src/franka_demo/goals.py) · [Trial loop](src/franka_demo/run.py) · [Actions](src/franka_demo/robot.py) · [Physics](src/franka_demo/physics.py) · [Evaluation](src/franka_demo/evaluate.py) | The simulator supplies RGB and hand state to the policy. A separate observer records the physical trace for scoring. |

## Train both stages

The [ViT-g/16 configuration](configs/vitg16.toml) uses 16-frame clips for pretraining and 8 observations for AC. Each epoch covers the windows in the training manifest. The Meta recipe also mixes sources, fixes updates per epoch and schedules multiple resolutions. The optional offline collector generates simulation data for testing the training code. All visual control evaluations use Meta's released weights.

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

To generate a larger example with the Franka arm, Robotiq hand and randomized objects and separate train/validation manifests, run the collector from the repository root.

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

At completion, `metrics.json` contains training and validation losses per epoch. AC metrics separate teacher forcing from autoregressive rollout. The exported `vjepa2_ac.safetensors` bundles the frozen encoder, trained predictor and architecture metadata.

To evaluate a trained export separately, create a new study directory using the same camera and point `VJEPA2_WEIGHTS` at the file for that single run.

```bash
mkdir -p runs/trained-franka/camera
cp reports/study/camera.json runs/trained-franka/camera/selection.json
uv run --no-sync python examples/record_goals.py --study runs/trained-franka
VJEPA2_WEIGHTS="$PWD/runs/ac/vjepa2_ac.safetensors" uv run --no-sync franka-demo \
  --root runs/trained-franka --trial 01-box-pick-place
```
