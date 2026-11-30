# Inference checkpoints

Download the [checkpoint bundle](https://github.com/LiYu267/RallySight/releases/download/v0.1.0/rallysight-inference-weights-v0.1.0.zip) from [Release v0.1.0](https://github.com/LiYu267/RallySight/releases/tag/v0.1.0).

| File | Role |
|---|---|
| `opponent_predictor.pt` | The supervised GRU predicts the opponent's contact and return. Both opponent-aware positioning strategies use these same weights. |
| `puck_tracker.pt` | The RGB model localizes the puck and forecasts its trajectory. |
| `strike_policy.pt` | The frozen Flow Matching policy proposes when and how to strike. |
| `manifest.json` | Per-file hashes, byte counts, source hashes, and the export check. |

The opponent predictor is also available as a [standalone download](https://github.com/LiYu267/RallySight/releases/download/v0.1.0/opponent_predictor.pt). From the RallySight root with PyTorch and NumPy installed:

```python
import torch
from src.opponent_anticipation import OpponentGRU

opponent = OpponentGRU().eval()
opponent.load_state_dict(
    torch.load("opponent_predictor.pt", map_location="cpu", weights_only=True)
)
```

For the original Buaa-WAM simulator, extract the ZIP in the **Buaa-WAM repository root** and run from that directory. The strike checkpoint resolves its tracker through the relative path inside the bundle:

```python
from world_model.joint_inference import JointHitPipeline

pipeline = JointHitPipeline("rallysight_weights/strike_policy.pt", device="cuda")
```

The tracker and strike checkpoints retain the trained tensors and inference settings and omit training paths and metadata. On four fixed CPU inputs, the exports produced exactly the same trajectory and strike outputs as the original checkpoints. The opponent predictor is byte-identical to the evaluated checkpoint. The bundle contains no PPO weights. Full rollouts still use the original simulator, assets, and deployment configuration.
