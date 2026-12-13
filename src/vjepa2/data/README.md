# Training data

Put each complete recording in exactly one of `train.jsonl` and `val.jsonl` before creating clips. Write one JSON object per line. Paths are relative to the manifest. Each video has its own measured states and issued commands.

```json
{"video":"traj-001/rgb.npy","states":"traj-001/states.npy","actions":"traj-001/actions.npy"}
```

`VideoDataset` requires only `video`. It accepts a uint8 RGB `.npy` array shaped `[N,H,W,3]`, or a video file such as MP4 decoded by the `video` installation extra. A sample's `video` is float32 `[3,T,H,W]`, bilinearly resized and normalized by ImageNet RGB mean and standard deviation. Frame order is preserved.

The ViT-g/16 video pretraining recipe samples one crop and one horizontal-flip decision for the whole clip. The crop covers 30–100% of the image area, its width-to-height ratio is sampled log-uniformly from 0.75 to 1.35, and the flip probability is 50%. The DROID action-conditioned training recipe requests 1.777 times the image area with the same aspect range. On normal camera frames this triggers the ten-attempt fallback, a centered crop at the nearest allowed aspect ratio. A square input keeps the whole frame. A 16:9 input keeps the central 1.35:1 region. The robot dataset disables horizontal flips to preserve action directions. Validation, inference and datasets created without an augmentation configuration use a deterministic centered square crop.

`TrajectoryDataset` additionally requires `states.npy` of shape `[N,7]` and `actions.npy` of shape `[N-1,7]`. Each sample contains the `T` measured states and the `T-1` commands between those observations. `clip_length` counts consecutive observed frames. `window_stride` sets the number of frames between adjacent window starts. Windows never cross recording boundaries.

The MuJoCo collector in `examples/prepare_franka_data.py` uses the Robotiq hand and randomizes the object, source, destination and lift height per episode. It records 31 RGB observations at 0.4 simulated second intervals and the corresponding Panda TCP states (XYZ in metres, extrinsic xyz Euler angles in radians, finger closedness in [0,1]). Before each move it records the commanded XYZ offset relative to the observed TCP, zero rotation change under the fixed-orientation servo, and desired closedness minus the observed closedness. It then executes the servo command and measures the next state and frame. Time stamps in `time_s.npy` are simulation seconds. The offline training collector uses scripted actions and retains every trajectory. The registered evaluation uses the released checkpoint and never invokes the collector. Training inputs consist of video, measured state and issued action.
