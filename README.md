# Spot Robot — Reinforcement Learning Locomotion

Training Boston Dynamics **Spot** to walk on flat and rough terrain using **NVIDIA Isaac Lab** and **Proximal Policy Optimization (PPO)**.

![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-0.54-green)
![RSL--RL](https://img.shields.io/badge/RSL--RL-4.x-blue)
![Python](https://img.shields.io/badge/Python-3.11-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## What This Project Does

This project teaches a simulated Spot robot to walk using **deep reinforcement learning**. The robot learns entirely through trial and error inside a physics simulator — no human demonstrations, no hand-crafted motion plans. Starting from random flailing, after thousands of training iterations it develops a stable, coordinated trot gait.

The trained policy runs at **50 Hz** (50 decisions per second) and controls all **12 joints** of Spot's legs simultaneously.

---

## How Reinforcement Learning Training Works

### The Core Idea

At every timestep, the robot:
1. **Observes** its state (joint angles, velocities, orientation, velocity command)
2. **Decides** an action (target joint positions for all 12 motors)
3. **Receives a reward** (did it walk well?)
4. **Updates its neural network** to get more reward next time

This loop repeats billions of times across thousands of parallel simulations running simultaneously on the GPU.

```
┌─────────────────────────────────────────────────────┐
│                  Training Loop                       │
│                                                      │
│  Observation → Neural Network → Action               │
│       ↑                              ↓               │
│   Environment ←── Reward ←── Physics Simulation     │
└─────────────────────────────────────────────────────┘
```

### Algorithm: Proximal Policy Optimization (PPO)

PPO is the industry-standard RL algorithm for continuous robot control. Key properties:

- **On-policy**: learns from its own experience, not stored replays
- **Clipped updates**: prevents the policy from changing too drastically in one step (clip parameter = 0.2), which stabilizes training
- **Actor-Critic architecture**: two networks work together — the **Actor** decides actions, the **Critic** estimates how good the current situation is

```
Observation (48 dims)
        │
        ▼
┌───────────────────┐     ┌───────────────────┐
│      Actor        │     │      Critic        │
│  Linear(48→512)   │     │  Linear(48→512)   │
│  ELU activation   │     │  ELU activation   │
│  Linear(512→256)  │     │  Linear(512→256)  │
│  ELU activation   │     │  ELU activation   │
│  Linear(256→128)  │     │  Linear(256→128)  │
│  ELU activation   │     │  ELU activation   │
│  Linear(128→12)   │     │  Linear(128→1)    │
└────────┬──────────┘     └────────┬──────────┘
         │                         │
         ▼                         ▼
   12 Joint Targets          Value Estimate
   (actions)                 (how good is this?)
```

The Critic is only used during training to guide learning. At deployment, only the Actor runs.

---

## Environments

| Gym ID | Terrain | Obs Dims | Training Envs | Max Iterations |
|---|---|---|---|---|
| `Isaac-Spot-Flat-v0` | Flat / cobblestone | 48 | 4096 | 20,000 |
| `Isaac-Spot-Flat-Play-v0` | Flat (visualisation) | 48 | 32 | — |
| `Isaac-Spot-Rough-v0` | Mixed curriculum terrain | 208 | 4096 | 30,000 |
| `Isaac-Spot-Rough-Play-v0` | Rough (visualisation) | 208 | 32 | — |

### Flat vs Rough Terrain

The **flat environment** trains Spot on cobblestone-like surfaces without any terrain awareness — the policy learns to walk using only body state.

The **rough environment** adds a **height scan** (160 ray-cast points around the robot's base) so the policy can "see" the ground ahead and adapt its gait to stairs, slopes, and bumpy surfaces.

---

## Observation Space (What the Robot Senses)

The policy receives 48 numbers every timestep (208 for rough terrain):

| Observation | Dimensions | Description |
|---|---|---|
| Base linear velocity | 3 | Body velocity in x, y, z (m/s) |
| Base angular velocity | 3 | Roll, pitch, yaw rate (rad/s) |
| Projected gravity | 3 | Gravity vector in robot frame — tells the robot if it's tilting |
| Velocity command | 3 | Target vx, vy, angular yaw from the operator |
| Joint positions | 12 | Current joint angles relative to standing default (rad) |
| Joint velocities | 12 | Current joint angular velocities (rad/s) |
| Last action | 12 | What the policy commanded last step |
| Height scan *(rough only)* | 160 | Ground elevation at 160 points around the robot |

Sensor noise is added during training (uniform ±0.1 m/s on velocities, ±0.05 rad on joint positions) so the policy learns to be robust to imperfect measurements — critical for real-world deployment.

---

## Action Space (What the Robot Controls)

The policy outputs **12 joint position targets** — one per motor (3 per leg: hip abduction, hip flexion, knee). These are **offsets from the default standing pose**, scaled by 0.2 rad, and sent to a PD controller running at 500 Hz inside the simulator.

```
Policy (50 Hz) → Joint Position Target → PD Controller (500 Hz) → Motor Torque
```

This two-level control structure means the policy doesn't need to worry about low-level torque control — it just decides where each joint should be.

---

## Reward Function (How the Robot Learns What "Good" Means)

The reward signal is the sum of these terms every timestep:

### Task Rewards (positive — do these)
| Reward | Weight | What it encourages |
|---|---|---|
| `base_linear_velocity` | +5.0 | Match the commanded forward/lateral speed |
| `base_angular_velocity` | +5.0 | Match the commanded turning rate |
| `gait` | +10.0 | Diagonal legs swing together (trot gait: FL+HR, FR+HL) |
| `air_time` | +5.0 | Each foot stays airborne for ~0.3s per step |
| `foot_clearance` | +0.5 | Feet lift to ~10cm during swing |

### Penalty Rewards (negative — avoid these)
| Penalty | Weight | What it prevents |
|---|---|---|
| `base_orientation` | -3.0 | Body tilting (keep level) |
| `base_motion` | -2.0 | Unnecessary body bouncing |
| `joint_position` | -0.7 | Joints straying far from default pose |
| `action_smoothness` | -1.0 | Jerky, oscillating commands |
| `air_time_variance` | -1.0 | Uneven step timing between legs |
| `foot_slip` | -0.5 | Feet sliding on the ground |
| `joint_torques` | -0.0005 | Energy waste |
| `joint_acceleration` | -0.0001 | Mechanical stress on joints |

The **gait reward** (weight 10.0, the highest) is key — it explicitly shapes the trot pattern by checking if diagonal leg pairs contact/lift in sync. Without it, the robot might learn to shuffle or hop instead of trot.

---

## Domain Randomisation (Sim-to-Real Transfer)

To make the policy robust to real-world conditions, during training the simulator randomly varies:

| Parameter | Range |
|---|---|
| Floor friction (static) | 0.3 – 1.0 |
| Floor friction (dynamic) | 0.3 – 0.8 |
| Robot body mass | ±2.5 kg |
| Random velocity pushes | ±0.5 m/s every 10-15 seconds |
| Initial joint positions | ±0.2 rad from default |

This forces the policy to learn strategies that work across a wide range of physical conditions rather than overfitting to perfect simulation parameters.

---

## Training Configuration

| Parameter | Flat | Rough |
|---|---|---|
| Parallel environments | 4096 | 4096 |
| Steps per update | 24 | 24 |
| Total steps per iteration | 98,304 | 98,304 |
| Mini-batches | 4 | 4 |
| Learning rate | 1e-3 (adaptive) | 1e-3 (adaptive) |
| Discount factor γ | 0.99 | 0.99 |
| GAE lambda | 0.95 | 0.95 |
| PPO clip | 0.2 | 0.2 |
| Entropy coefficient | 0.005 | 0.005 |
| Target KL divergence | 0.01 | 0.01 |
| Max gradient norm | 1.0 | 1.0 |
| Max iterations | 20,000 | 30,000 |
| Expected training time | ~8 hours | ~12+ hours |

The **adaptive learning rate** schedule automatically adjusts the learning rate to keep the KL divergence between old and new policies near 0.01 — preventing both too-slow learning and destabilising policy jumps.

---

## Setup & Installation

> Requires: NVIDIA Isaac Lab installed with `env_isaaclab` conda environment.

```cmd
cd C:\Users\Owner\Projects\IsaacLab\IsaacLab
isaaclab.bat -p -m pip install -e C:\Users\Owner\Projects\SpotRobot
```

---

## Training

Run from `C:\Users\Owner\Projects\SpotRobot`:

```cmd
:: Flat terrain (faster, good starting point)
python scripts\rsl_rl\train.py --task Isaac-Spot-Flat-v0 --num_envs 4096

:: Rough terrain (longer, policy learns height-aware locomotion)
python scripts\rsl_rl\train.py --task Isaac-Spot-Rough-v0 --num_envs 4096

:: Resume after a crash
python scripts\rsl_rl\train.py --task Isaac-Spot-Rough-v0 --num_envs 4096 --resume

:: Quick test run (500 iterations)
python scripts\rsl_rl\train.py --task Isaac-Spot-Flat-v0 --num_envs 64 --max_iterations 500
```

Checkpoints are saved every 100 iterations to `logs\rsl_rl\<experiment_name>\<timestamp>\`.

---

## Visualisation

```cmd
:: Use the official Isaac Lab pretrained policy (downloads automatically)
python scripts\rsl_rl\play.py --task Isaac-Velocity-Flat-Spot-Play-v0 --use_pretrained_checkpoint --num_envs 32

:: Play your own trained policy (latest checkpoint auto-detected)
python scripts\rsl_rl\play.py --task Isaac-Spot-Flat-Play-v0 --num_envs 32

:: Play a specific checkpoint
python scripts\rsl_rl\play.py --task Isaac-Spot-Flat-Play-v0 ^
    --checkpoint logs\rsl_rl\spot_robot_flat\2025-01-01_12-00-00\model_20000.pt

:: Record a video
python scripts\rsl_rl\play.py --task Isaac-Spot-Flat-Play-v0 --video --video_length 500
```

The policy is automatically exported to `TorchScript (.pt)` and `ONNX (.onnx)` formats for deployment.

---

## Project Structure

```
SpotRobot/
├── setup.py                          # pip-installable package
├── README.md
├── scripts/
│   └── rsl_rl/
│       ├── train.py                  # Training entry point
│       ├── play.py                   # Visualisation entry point
│       └── cli_args.py               # Command-line argument helpers
└── spot_robot/
    └── tasks/
        └── locomotion/
            ├── __init__.py           # Gym environment registration
            ├── flat_env_cfg.py       # Flat terrain environment config
            ├── rough_env_cfg.py      # Rough terrain environment config
            └── agents/
                └── rsl_rl_ppo_cfg.py # PPO hyperparameters
```

---

## Real Robot Deployment

After training, the policy can be deployed on a real Spot robot:

1. Export the policy (happens automatically in `play.py`) → `policy.pt`
2. Connect a laptop to Spot over WiFi/Ethernet
3. Install `bosdyn-client` (Boston Dynamics SDK)
4. Write a deployment loop that reads Spot's joint states and IMU, formats them into the 48-dim observation vector, runs inference on `policy.pt`, and sends joint position commands back to Spot at 50 Hz

The key challenge is **sim-to-real transfer** — the domain randomisation in training is specifically designed to bridge the gap between simulation and the real world.

---

## Hardware Requirements

| Task | Min VRAM | Recommended `--num_envs` |
|---|---|---|
| Flat terrain | 8 GB | 4096 |
| Rough terrain | 12 GB | 2048–4096 |

---

## References

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) — NVIDIA's robot learning framework
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — PPO implementation by ETH Zurich Robotic Systems Lab
- [Boston Dynamics Spot](https://bostondynamics.com/products/spot/) — Robot hardware
- Schulman et al. (2017) — [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Kumar et al. (2021) — [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034)
