import torch

path = r"C:\Users\Owner\Projects\IsaacLab\IsaacLab\.pretrained_checkpoints\rsl_rl\Isaac-Velocity-Flat-Spot-v0\checkpoint.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=False)

print("Top-level keys:", list(ckpt.keys()))
print()
print("model_state_dict layers:")
for k, v in ckpt["model_state_dict"].items():
    print(f"  {k}: {v.shape}")
