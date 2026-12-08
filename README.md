# V-JEPA 2 in PyTorch

How does a model go from watching a video to choosing a move? This CPU demo follows the two training stages in V-JEPA 2. First, the model predicts features of hidden video regions. Then an action-conditioned predictor learns how those features change when a hand moves. At planning time, it scores candidate moves by how close their predicted features come to a goal image. [V-JEPA 2 paper](https://arxiv.org/abs/2506.09985v1)

## Run the demo

Keep the six Python files together and open a terminal in the folder containing [demo.py](demo.py). The only third-party dependency is PyTorch 2.0 or later. If your environment already has it, skip the installation command.

```bash
python -m pip install "torch>=2.0"
python demo.py
```

In a hosted Jupyter or Colab notebook, place the six files in the notebook's working directory. Install PyTorch with `%pip install "torch>=2.0"` if needed, then run `%run demo.py` in a cell.

The demo generates two clips of a bright rectangle moving in opposite directions, along with matching hand states and actions. It starts with random weights and takes one optimizer step per training stage. The first lines show a video batch of shape `(2, 3, 6, 64, 64)` and a tubelet grid of `(3, 4, 4)`. Later lines show the losses, scores for two possible moves, and the planner's chosen action. Once PyTorch is installed, the demo runs offline on CPU with its own inputs and weights.

## Follow the paper in the code

| Paper | Where to look | What to follow |
| --- | --- | --- |
| Fig. 2, left · Eq. (1) | [VJEPA2.pretraining_loss](vjepa2.py) | The student encodes the visible tubelets. The predictor estimates a feature vector at each hidden position. The teacher encodes the whole clip. The same `hidden_ids` select the teacher vectors used to compute the mean absolute error. |
| Fig. 2, left · teacher update | [VJEPA2.update_target_encoder](vjepa2.py) | Gradients stop at the teacher's output. After the optimizer updates the student, the teacher moves a fraction `1 − 0.99925` of the way toward the new student weights. This is the exponential moving average (EMA). |
| Fig. 2, right · Eq. (2) | [VJEPA2AC.encode_frames and training_losses](vjepa2_ac.py) | Freeze the Stage 1 teacher. Encode each frame independently by duplicating it to fill a two-frame tubelet. The predictor uses observed features, hand states, and actions to predict the next frame's features. Feeding it the observed visual history is called *teacher forcing*. |
| Eqs. (3) and (4) | [VJEPA2AC.training_losses](vjepa2_ac.py) | Start at the first frame and feed the first visual forecast back into the predictor. The second forecast uses that prediction and the recorded hand states and actions. Gradients flow through both forecasts. Add the rollout loss to the teacher-forcing loss. |
| Fig. 7 · Eq. (5) | [goal_energy and plan_one_move](planning.py) | Hold the current observation and goal fixed. Score each action by the mean absolute difference between its predicted features and the goal features. The cross-entropy method (CEM) keeps the lowest-scoring samples and uses them to refine the next round of proposals. |

The default run follows Eq. (3) and scores the second forecast at the end of the two-step rollout. To average the errors of both forecasts, as the released trainer does, run the command below. Both modes use the same teacher-forcing loss. [Paper, §3.1](https://arxiv.org/pdf/2506.09985v1#page=9) · [Released training loop](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_droid/train.py#L425-L449)

```bash
python demo.py --rollout-supervision code
```

## Count the tokens

**Video pretraining.** The input axes are batch, color channels, frames, height, and width. A patch covers 16 × 16 pixels in one frame. A tubelet covers that same patch across two consecutive frames and becomes one token. A six-frame, 64 × 64 clip therefore gives `(6 / 2) × (64 / 16) × (64 / 16) = 48` tokens. Each token keeps its original time, row, and column coordinates for 3D rotary position encoding, even when its neighbors are hidden. [Video encoder and masks](vjepa2.py) · [Transformer and position encoding](transformer.py)

**Action-conditioned prediction.** Duplicating one 64 × 64 frame gives one temporal slice with 4 × 4 visual tokens. Adding one action token and one hand-state token gives **18 tokens per step**. At the paper's 256 × 256 resolution, the same count is **258** (1 + 1 + 16 × 16). Tokens can attend to their own step and earlier steps. Only the visual-token outputs form the forecast for the next frame. [ActionConditionedPredictor](vjepa2_ac.py)

## Demo and reference settings

| Setting | CPU demo | ViT-g reference or tabletop planner |
| --- | --- | --- |
| Video encoder (width / layers / heads) | 96 / 2 / 4 | 1408 / 40 / 22 |
| Masked-feature predictor (width / layers / heads) | 48 / 2 / 4 | 384 / 12 / 12 |
| Action-conditioned predictor (width / layers / heads) | 96 / 2 / 4 | 1024 / 24 / 16 |
| One-step CEM (candidates / elites / rounds) | 32 / 5 / 3 | 800 / 10 / 10 |

One masking view samples eight rectangles, each targeting about 15% of the spatial area. The other samples two, each targeting about 70%. Rectangles can overlap. Each mask extends across time, and the demo shares it across the batch so the two clips are easy to compare. [Video pretraining configuration](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/configs/train/vitg16/pretrain-256px-16f.yaml) · [Action-conditioned configuration](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/configs/train/vitg16/droid-256px-8f.yaml)

The planner varies three translation components and the gripper command while holding rotation fixed. The demo chooses one move. In closed-loop model predictive control, the robot executes a move, observes the scene again, and replans from that observation. [Reference planner](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/notebooks/utils/mpc_utils.py)

With identical small-model weights on CPU in float32 and a 4 × 4 spatial grid, the maximum absolute difference from the reference implementation was below 0.000002 for full-clip encoding, visible-token encoding, masked-feature prediction, and normalized action-conditioned prediction. [Reference encoder](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/vision_transformer.py) · [Masked-feature predictor](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/predictor.py) · [Action-conditioned predictor](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/ac_predictor.py)

## The other two branches in Figure 1

The final two output lines show how frozen video features can be read in different ways. For classification, `AttentiveProbe` mixes visual tokens through three self-attention layers, then uses a learned query to pool them into one vector per clip. Its output has shape `(2, 2)` for two clips and two classes. For language alignment, `LanguageProjector` maps each of the 48 visual tokens through two linear layers to a width of 64, giving `(2, 48, 64)`. These tokens are the input a language model would receive. Generating video answers also requires a language model trained to use them. [Demo readouts](readouts.py) · [Reference attentive pooler](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/models/attentive_pooler.py) · [Paper, Appendix E](https://arxiv.org/pdf/2506.09985v1#page=45)
