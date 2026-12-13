# Franka study • progress snapshot

13 December 2026. **2 of 100 trials scored** in the [registered order](manifest.json). The first independent carry test had started. Its initial state is a separate held-object reset. No carry or complete placement has a score in this snapshot. Each task has its own success rule, so the two scores do not estimate a pick-and-place success rate.

| Task | Scored / planned | Measurement | Outcome |
|---|---:|---|---|
| Reach | 1 / 10 | Final XYZ error 14.59 mm, including +12.65 mm in Z | Within the 20 mm tolerance |
| Grasp | 1 / 30 | Final XY offset from the initial box center 9.29 mm. Relative drift over 0.5 s was 0.70 mm. | Passed the tabletop contact check |
| Carry | 0 / 30 | Starts with the object held | Unscored |
| Pick-and-place | 0 / 30 | Starts with the hand open and the object on the table | Unscored |

[Scores and signed errors](results.csv) · [Decision log](decisions.csv) · [Physical observations](observations.json) · [Verification](verification.json)

### How to interpret the grasp

The first action closed the hand to a measured 27.84 mm opening while the TCP was still 143.46 mm above the table. The box is 50 mm wide. At step 4, contact on both sides had begun but the relative drift over the preceding half-second was 9.84 mm, above the 5 mm limit. The complete placement schedule switches to its transport goal at this point. Independent grasp continues using the same goal image for another four decisions.

A supplementary [500 Hz replay](replay-500hz/summary.csv) was added after the trial started. It uses exactly the recorded commands and leaves the original 20 Hz score unchanged. At the end of step 7, all 11 observations in the last half-second showed two contacts. Only 232 of 251 physics samples did. At the end of settling, all 251 samples showed contact and positive normal forces at both fingers. The table still carried load throughout this window. The [mean normal load](replay-500hz/01-box-grasp.json) on the table was 42.75 N, compared with about 0.78 N from gravity alone. The maximum measured lift during bilateral contact was less than 0.1 mm. The observations support a stable contact under downward pressure. They do not establish that the object could be lifted.

[Contact windows after each decision](grasp-windows.csv) · [Grasp trace](trials/01-box-grasp/trace.csv) · [Reach trace](trials/01-box-reach/trace.csv)

### Evidence and verification

Each trial folder includes the 256 × 256 camera inputs, goal, final image, measured trace, compressed action log with all CEM samples and costs, score, two H.264 recordings and their timing and checksum report. Simulation-time playback uses 20 fps. Elapsed-time playback holds the most recent image while planning. The run used MuJoCo 4.1.0, the released FP16 checkpoint and one RTX 2070.

The published runner removes unused modes from the code that launched the batch. The registered manifest, image hashes, actions, timing and scores are unchanged. The CPU check below regenerates the 180 reference files and verifies the 96,000 logged candidates, scores, timing and video hashes. It reproduces both physics traces and compares all 184 original observations. It does not recompute the model's visual costs.

From the project root, complete [setup steps 1–3](../../README.md#deploy-from-a-clean-machine) for the environment and robot assets. The CPU replay needs no NVIDIA driver, GPU or model weights. Use a fresh review directory. Exact image and physics comparisons assume the same renderer, assets and package versions.

```bash
source runs/env.sh
(
  set -e
  review=runs/review
  mkdir -p "$review/camera"
  cp reports/study/camera.json "$review/camera/selection.json"
  uv run --no-sync python examples/record_goals.py --study "$review"
  cmp reports/study/manifest.json "$review/manifest.json"
  cp -R reports/study/trials "$review/"
  for log in "$review"/trials/*/actions.jsonl.gz; do
    gzip -dc "$log" > "$(dirname "$log")/actions.jsonl"
  done
  uv run --no-sync franka-demo --root "$review" --report
  uv run --no-sync python examples/verify_study.py --root "$review"
  uv run --no-sync python examples/analyze_study.py --root "$review"
  uv run --no-sync python examples/replay_contacts.py --root "$review"
  diff -u --strip-trailing-cr reports/study/replay-500hz/summary.csv "$review/replay-500hz/summary.csv"
)
```

Open `runs/review/index.html` to inspect the two completed trials. The other 98 entries remain unscored. Use a separate directory for new inference.

The [camera selection](camera.json), [gripper mechanics](mechanics.json), [interaction predictions](interaction.json) and [search comparison](search.json) are calibration and diagnostic measurements for this study. They do not count as formal attempts.
