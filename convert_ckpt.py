"""Convert old rsl-rl (<4.0) checkpoint format to new rsl-rl (>=4.0) format.

Old format keys: actor.X.weight/bias, critic.X.weight/bias, std
New format keys: mlp.X.weight/bias (separate actor/critic dicts), distribution.std
"""

import os
import shutil
import torch

path = r"C:\Users\Owner\Projects\SpotRobot\.pretrained_checkpoints\rsl_rl\Isaac-Velocity-Flat-Spot-v0\checkpoint.pt"

ckpt = torch.load(path, map_location="cpu", weights_only=False)
old_state = ckpt["model_state_dict"]

# --- Build actor_state_dict ---
actor_state = {}
for k, v in old_state.items():
    if k.startswith("actor."):
        new_key = k.replace("actor.", "mlp.", 1)
        actor_state[new_key] = v
# action noise std lives in the distribution sub-module
actor_state["distribution.std_param"] = old_state["std"]

# --- Build critic_state_dict ---
critic_state = {}
for k, v in old_state.items():
    if k.startswith("critic."):
        new_key = k.replace("critic.", "mlp.", 1)
        critic_state[new_key] = v

# --- Backup original and save converted ---
backup_path = path.replace(".pt", "_backup_old_format.pt")
shutil.copy(path, backup_path)
print(f"Backup saved: {backup_path}")

ckpt["actor_state_dict"] = actor_state
ckpt["critic_state_dict"] = critic_state

torch.save(ckpt, path)
print(f"Converted checkpoint saved: {path}")
print()
print("actor_state_dict keys:", list(actor_state.keys()))
print("critic_state_dict keys:", list(critic_state.keys()))
