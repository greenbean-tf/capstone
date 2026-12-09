# Learning Color-Conditioned Pick-and-Place from Synthetic Demonstrations

**Franka Panda · NVIDIA Isaac Sim / Isaac Lab · LeRobot · Action Chunking with Transformers (ACT)**

*AI Capstone, National Yang Ming Chiao Tung University (NYCU), Spring 2026 — Team 12*

<p align="center">
  <img src="docs/media/advanced_color_sort.gif" width="760" alt="Franka arm sorting green, blue and red blocks into matching baskets">
  <br>
  <em>Color Sort Blocks task: each block must go into the basket of its own color. Front and wrist cameras, 8× speed.</em>
</p>

---

## TL;DR

- **End-to-end imitation-learning pipeline in simulation.** We built every stage ourselves: scene sampling → scripted expert → dataset → policy training → closed-loop evaluation, all on a 7-DoF Franka Panda arm in Isaac Sim.
- **575 expert demonstrations (~1.16 M frames) generated fully in simulation**, after real-world capture with the Universal Manipulation Interface (UMI) turned out to give only 8 usable scenes. Both datasets are public on Hugging Face.
- **A harder task we designed ourselves.** We extended a single-basket task into *color sorting* with three baskets, so the policy has to connect what an object looks like with where it must go.
- **A failure analysis, not just a number.** Per-stage success drops from **50 % → 30 % → 20 %** along the sort sequence. This matches the expected pattern of compounding error in behavior cloning, and it points to concrete next steps: recovery data and DAgger.

---

## Demo

| Entry level — Toy Block Collection | Advanced level — Color Sort Blocks |
|:---:|:---:|
| <img src="docs/media/scene_entry.png" width="380"> | <img src="docs/media/scene_advanced.png" width="380"> |
| Collect three blocks into **one** basket | Put each block into the **color-matched** basket |

<p align="center">
  <img src="docs/media/entry_toy_collection.gif" width="760" alt="Franka arm collecting three blocks into a single basket">
  <br>
  <em>Entry-level task. Front and wrist cameras, 8× speed.</em>
</p>

> The clips are episodes from our generated training datasets, produced by the scripted expert described below. They show the observations the policy learns from. Policy success rates are reported in [Results](#results).

📺 **Full project presentation (video):** [Google Drive](https://drive.google.com/file/d/1qLTm4nvLuys3juor9elS7TpbyetjbJUX/view)
📄 **Reports:** [Entry level (PDF)](https://drive.google.com/file/d/1RK1E-nx_OeFLz4TTStX__QoN9rBXPxS3/view) · [Advanced level (PDF)](https://drive.google.com/file/d/1NqjjdE8KhtqRkgldHCtnW2rBP8O2j0Kx/view)

---

## Problem

Three toy blocks (a green bridge, a blue cylinder and a red triangular prism) are placed at random on a table. A Franka Panda arm has to pick each one up and drop it in a basket. The policy sees only:

- RGB images from a **fixed front camera** and a **wrist camera**, and
- the robot's **joint positions**.

It outputs joint-position targets and a gripper command. It is **never** given the true object positions, so it must find each block from pixels.

| | Entry level | Advanced level (our extension) |
|---|---|---|
| Baskets | 1 shared basket | 3 baskets: green, blue, red |
| Success | all 3 blocks in the basket | **every** block in the basket of **its own color** |
| What the policy must learn | where the blocks are | where the blocks are **and** which basket each color belongs to |
| Episode length | ~2,000 steps (~70 s) | ~2,000 steps (~70 s) |

---

## Pipeline

```mermaid
flowchart LR
    A[Scene sampler<br/>reachability-constrained<br/>random block poses] --> B[Isaac Sim scene<br/>Franka + table + baskets]
    B --> C[Scripted expert<br/>7-phase FSM + DLS IK]
    C -->|success filter| D[(LeRobot dataset<br/>front + wrist RGB,<br/>joint states, actions)]
    D --> E[ACT policy training<br/>LeRobot]
    E --> F[Closed-loop rollout<br/>in Isaac Sim]
    F --> G[Per-color success metrics]
    U[UMI human demos<br/>+ SLAM] -.->|only 8 usable scenes| A
```

---

## Method

### 1. Scene generation: why real-world capture was not enough

We first recorded human demonstrations with the **Universal Manipulation Interface (UMI)** [1] and used SLAM to rebuild block poses in simulation. Most of the rebuilt scenes put a block off the edge of the simulated table, so only **8** scenes could be used.

We replaced this with a **random scene sampler** that uses rejection sampling ([`generate_synthetic_poses.py`](scripts/datagen/generate_synthetic_poses.py), [`…_advanced.py`](scripts/datagen/generate_synthetic_poses_advanced.py)). A sampled block position is kept only if it meets all three rules:

- **Reachable:** 0.30–0.58 m from the robot base. Closer than that, the arm is near a singular configuration; farther, it is almost fully stretched and inverse kinematics becomes unreliable.
- **Spaced out:** at least 15 cm from every other block, so the gripper can reach one block without hitting another.
- **Clear of the baskets:** blocks spawn on the far side of the basket row, which leaves room for the arm to approach.

### 2. Scripted expert (finite-state machine)

A finite-state machine (FSM) runs a 7-phase routine for each block: **hover → approach → grasp → lift → move above basket → lower → release**
([`state_machine/`](packages/simulator/src/simulator/datagen/state_machine/)).

- Each target pose in world space is turned into joint targets with **damped least-squares inverse kinematics**. Every step's move is capped, so the demonstrations are smooth rather than jerky.
- In the advanced task, a fixed mapping from block to basket sends each block to the basket of its color. The three baskets share one 3D model and get their colors at runtime ([`color_sort_blocks_env_cfg.py`](packages/simulator/src/simulator/tasks/color_sort_blocks/color_sort_blocks_env_cfg.py)). They are **kinematic** bodies, so a stray arm contact cannot push them out of place.
- An episode is saved **only if it succeeds**, checked against the same rule used in evaluation.
- We sped up generation by resetting and reusing the scene between episodes instead of reloading it, and by removing the real-time rate limit.

| Dataset | Episodes | Frames | Link |
|---|---:|---:|---|
| Entry: Toy Block Collection | 350 | 688,500 | [`greenbeanleo/toyblock_synth_dataset`](https://huggingface.co/datasets/greenbeanleo/toyblock_synth_dataset) |
| Advanced: Color Sort Blocks | 225 | 467,804 | [`greenbeanleo/color_sort_blocks_dataset`](https://huggingface.co/datasets/greenbeanleo/color_sort_blocks_dataset) |

### 3. Policy: from Diffusion Policy to ACT

We started with **Diffusion Policy** [3]. It needs many denoising passes at every step, so on our compute budget training was slow and the resulting policy did not produce coherent behavior. We switched to **ACT** [2], which predicts a whole chunk of future actions in one forward pass:

- **Vision:** a ResNet-18 encodes each camera image.
- **Style latent:** a conditional variational autoencoder (CVAE, Transformer) captures the variation in the demonstrations during training.
- **Action decoder:** a Transformer outputs the next *K* = 100 actions at once. Predicting chunks shortens the effective decision horizon and reduces compounding error.

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| Chunk size *K* | 100 | Optimizer | AdamW |
| Batch size | 8 | Learning rate | 1 × 10⁻⁵ |
| Encoder / decoder layers | 4 / 7 | Weight decay | 1 × 10⁻⁴ |
| Hidden dim / heads | 512 / 8 | KL weight | 10 |
| Vision backbone | ResNet-18 (trained from scratch) | Training steps (entry) | 500 K |

---

## Results

Each policy ran 20 closed-loop trials in Isaac Sim with randomized block positions.

**Entry level: Toy Block Collection**

| Metric | Value |
|---|---|
| Full-task success (all 3 blocks in the basket) | **15 %** (3 / 20) |

**Advanced level: Color Sort Blocks**

| Metric | Success rate | Count |
|---|---:|---:|
| Green block → green basket (1st in the sequence) | 50 % | 10 / 20 |
| Blue block → blue basket (2nd) | 30 % | 6 / 20 |
| Red block → red basket (3rd) | 20 % | 4 / 20 |
| **Full task (all three sorted correctly)** | **15 %** | 3 / 20 |
| Average completion time (successful trials) | 21.3 s | — |

---

## Analysis: what limits performance

**1. Compounding error over a long sequence.** Success falls step by step along the sort order: 50 % → 30 % → 20 %. The policy handles the first pick-and-place well. Each later stage, though, starts from a state shaped by the small position and timing errors of the stages before it. By the third block, the robot is often in a state the demonstrations never covered. Action chunking (*K* = 100) cuts down how often this happens, but it does not remove the underlying covariate shift.

**2. The "perfect expert" problem.** Human demonstrations naturally include small corrections. Our FSM expert is kinematically perfect, so the dataset holds **no recovery behavior**: no re-grasping after a slip, no correction after the gripper touches a basket. When the policy drifts a little off course, it has never seen how to get back.

**3. Compute budget.** Limited GPU time cut training of the advanced policy short and ruled out ablations over chunk size and KL weight.

These findings point to the next steps:

- **Noise injection in the expert.** Perturb approach angles and gripper offsets during data generation, so the expert produces corrective trajectories the policy can learn from.
- **DAgger-style interactive imitation learning.** Let a person correct the policy during rollouts and add those corrections to the dataset.
- **Systematic ablations** of chunk size, KL weight and dataset size.

---

## Repository guide

| Path | What it contains |
|---|---|
| [`packages/simulator/src/simulator/tasks/color_sort_blocks/`](packages/simulator/src/simulator/tasks/color_sort_blocks/) | Advanced task: scene with 3 colored kinematic baskets, per-color success check, gym registration |
| [`packages/simulator/src/simulator/tasks/toy_blocks_collection/`](packages/simulator/src/simulator/tasks/toy_blocks_collection/) | Entry task environment |
| [`packages/simulator/src/simulator/datagen/state_machine/`](packages/simulator/src/simulator/datagen/state_machine/) | FSM experts with damped least-squares IK |
| [`scripts/datagen/`](scripts/datagen/) | Scene sampler and data-generation loop (writes LeRobot format) |
| [`scripts/rollout.py`](scripts/rollout.py) | Closed-loop policy evaluation with per-color metrics |
| [`eval/`](eval/) | Evaluation environments with domain randomization |
| [`docs/`](docs/) | Detailed guides: data generation, training, rollout |

## Reproducing the results

Setup, data generation, training and evaluation commands are in **[docs/setup.md](docs/setup.md)** and **[docs/getting_started.md](docs/getting_started.md)**.

The datasets above and the trained checkpoints are public on Hugging Face:
- [`greenbeanleo/toyblocks_act_policy_v5`](https://huggingface.co/greenbeanleo/toyblocks_act_policy_v5) (entry level)
- [`greenbeanleo/color_sort_blocks_act_policy_v1`](https://huggingface.co/greenbeanleo/color_sort_blocks_act_policy_v1) (advanced level)

---

## Team

| Member | Main responsibilities |
|---|---|
| 林程亮 | UMI data collection, Isaac Sim setup, dataset pipeline |
| 霍朝元 | ACT policy training, hyperparameter tuning, evaluation |
| 梁家熏 | Evaluation, rollout analysis, Hugging Face model deployment |
| 黃昱傑 | Report writing, presentation, data quality analysis |

## References

1. C. Chi et al. *Universal Manipulation Interface: In-the-Wild Robot Teaching Without In-the-Wild Robots.* RSS 2024.
2. T. Z. Zhao et al. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). RSS 2023.
3. C. Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* IJRR 2025.
4. NVIDIA Isaac Sim / Isaac Lab; Hugging Face LeRobot.

Built on top of the course-provided AI Capstone codebase (UMI, Isaac Lab and LeRobot integration). See [LICENSE](LICENSE).
