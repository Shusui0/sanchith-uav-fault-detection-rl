# Project 1 Report: Fixed-Wing UAV Fault Detection & 3D Safe-Landing RL

## 1. What This Project Does

This project detects mid-flight faults in a fixed-wing drone (UAV) using its onboard sensor logs, and trains a simulated drone to land safely in a 3D airspace with wind and obstacles.

When an engine loses power or a wing flap gets stuck during autonomous flight, the autopilot and sensors immediately show unusual vibrations, speed drops, and tracking errors. Our machine learning models read short 2-second time windows of flight telemetry to catch those faults fast, while a 3D reinforcement learning simulation compares Q-learning and SARSA for obstacle-aware landing.

For example, if the drone's commanded roll angle differs sharply from its measured roll angle over a 2-second window, the fault detector raises an alarm within fractions of a second after the failure begins.

---

## 2. Dataset & Causal Flight Windowing

We use the Carnegie Mellon University **ALFA (Air Lab Failure and Anomaly)** fixed-wing UAV dataset (`47` processed autonomous flight sequences).

One flight (`carbonZ_2018-07-18-12-10-11_no_ground_truth`) lacks failure status ground truth, so we exclude it, leaving **46 labeled flights**: `10` completely normal flights (`no_failure`) and `36` flights with real engine, aileron, elevator, or rudder failures. Each flight contains multiple ROS topics recorded at different rates (`imu-data`, `nav_info-roll/pitch/yaw/airspeed/errors`, `vfr_hud`, and `rc-out`). We align every flight onto a uniform `0.25`-second (`4 Hz`) timeline using **backward-only** `merge_asof` (so no future sensor message ever leaks backward) and extract causal `2.0`-second sliding windows (`8` samples, `0.5s` stride) with **155 summary features** (`mean`, `std`, `min`, `max`, and `delta` across 31 physical & tracking-error channels).

For example, at `t = 117.0s`, a window summarizes only sensor readings between `115.0s` and `117.0s`, labeled `1` (`fault`) if `t` is at or after the ground-truth `failure_status` timestamp and `0` (`normal`) otherwise.

---

## 3. Whole-Flight Grouping & Zero Data Leakage

We split strictly by **whole flight** (`GroupKFold` / `StratifiedGroupKFold`), never by random rows.

Splitting individual 2-second rows randomly would put overlapping windows from the same flight in both training and testing, letting models memorize flight-specific wind or altitude rather than real fault physics. Instead, we hold out **10 complete test flights** (`8` fault flights across engine, aileron, elevator, and rudder + `2` no-failure flights = **2,172 windows**: `1,718` normal, `454` fault) and evaluate them **only once** at the end. Inside 5-fold `StratifiedGroupKFold` over the remaining **36 training flights** (`7,066` windows: `5,990` normal, `1,076` fault), median imputation (`SimpleImputer`) and feature scaling (`StandardScaler`) are fit only on each fold's training flights.

For example, when testing on flight `carbonZ_2018-09-11-15-05-11_1_elevator_failure`, zero windows from that flight ever appeared in training, validation, or scaling statistics.

---

## 4. Models, Tuning, and Detection Delay

We compare five models: **Decision Tree**, **KNN**, **Random Forest**, **XGBoost (GPU)**, and **ANN (PyTorch GPU on RTX 4060)**.

Each model is tuned with **Optuna** on 5-fold `StratifiedGroupKFold` F1 score, stopping automatically after **15 consecutive trials without improvement** (and guarded by a 100-minute hard timer plus resume checkpoints; full training + RL finished in **174.39 seconds**). Besides standard recall, F1, precision, accuracy, and confusion matrices, we measure **detection delay**: how many seconds pass after the true failure timestamp before the model fires its first true fault alert on each held-out fault flight.

For example, if an engine stops at `73.26s` and the model first predicts `1` at `73.84s`, its detection delay on that flight is `0.58s`.

---

## 5. Final Held-Out Test Flight Results (Evaluated Once)

| Model | CV F1 | CV Recall | Test Recall | Test Precision | Test F1 | Test Accuracy | Fault Flights Detected | Mean Delay (s) | Median Delay (s) | False Alarm Rate (Pre/Normal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANN (PyTorch GPU) | 0.7692 | 0.7895 | **0.7247** | 0.7669 | **0.7452** | **0.8964** | **8/8** | 1.612 | 0.397 | 0.0658 |
| DecisionTree | 0.7493 | 0.6632 | 0.4361 | 0.8839 | 0.5841 | 0.8702 | 7/8 | 1.693 | **0.300** | 0.0144 |
| XGBoost (GPU) | **0.7823** | 0.6972 | 0.4273 | 0.9194 | 0.5835 | 0.8725 | 7/8 | **0.978** | 0.583 | 0.0109 |
| RandomForest | 0.7547 | 0.6639 | 0.4009 | **0.9891** | 0.5705 | 0.8738 | 7/8 | 2.264 | 0.583 | **0.0013** |
| KNN | 0.6622 | 0.6033 | 0.3458 | 0.8051 | 0.4838 | 0.8458 | 7/8 | 1.871 | 0.993 | 0.0244 |

**Key takeaway:** On unseen test flights, the **PyTorch GPU ANN** (trained with class-balanced `BCEWithLogitsLoss`) achieved by far the strongest recall (**0.7247**) and F1 (**0.7452**), detecting **all 8/8 held-out fault flights** with a median detection delay of just **0.397 seconds**. Tree models (XGBoost and Random Forest) achieved very high precision (**0.9194** and **0.9891**) and ultra-low false alarm rates (**0.0109** and **0.0013**), but missed more post-fault windows (`0.40–0.44` recall) and missed 1 of 8 fault flights.

---

## 6. Reinforcement Learning: 3D Drone Safe Landing (Simulation)

> **Important Note:** The 3D drone airspace is a **discrete `5 x 6 x 6` grid simulation** (`altitude z = 0..4`, `x = 0..5`, `y = 0..5`) built to compare Q-learning and SARSA, not a real physical UAV flight controller.

The simulated drone starts at high altitude `(z=4, x=0, y=0)` and must land on the pad `(z=0, x=5, y=4)` while avoiding 3D building columns of varying heights and a stochastic eastward (`+y`) wind gust (`20%` chance per airborne step). Every step costs `-1`, hitting an obstacle costs `-100` (terminal), landing off the pad at `z=0` costs `-80` (terminal), and reaching the landing pad gives `+120`. We trained **2,000 episodes** across **5 random seeds** (`42, 101, 202, 303, 404`).

| Algorithm | Mean Reward (Last 100 Episodes) | Std Across 5 Seeds | Safe Landing Rate (Last 100) |
|---|---:|---:|---:|
| SARSA (On-Policy) | **63.644** | 17.900 | **79.6%** |
| Q-learning (Off-Policy) | 46.048 | 27.873 | 73.0% |

For example, because Q-learning updates toward the theoretical greedy maximum, it picks tighter paths close to 3D building columns where wind gusts or exploratory moves cause crashes (`-100`). SARSA learns from the actual noisy actions it experiences, picking a wider, safer high-altitude approach with higher reward (`63.644` vs `46.048`) and higher landing success (`79.6%` vs `73.0%`).

---

## 7. Plots Saved in `results/`
- `model_comparison.png`: Held-out test recall, F1, and precision across all 5 models.
- `confusion_matrices.png`: Binary (`Normal` vs `Fault`) confusion matrices on the 10 test flights.
- `detection_delay.png`: Mean detection delay in seconds per model.
- `feature_importance.png`: Top 15 telemetry features ranked by XGBoost.
- `rl_reward_per_episode.png`: Q-learning vs SARSA reward curve (mean +/- std over 5 seeds).
- `rl_landing_3d_paths.png`: 3D visualization of obstacles, landing pad, and learned flight paths.
