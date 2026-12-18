# Fixed-Wing UAV Fault Detection & Safe-Landing RL

**Author:** Sanchith S Hallinar  
**Folder:** `ml-projects/Sanchith_S_Hallinar/` (fully self-contained)

## Overview
1. **Supervised ML / DL:** Detect actuator and engine faults in fixed-wing UAV autonomous flight logs using the CMU ALFA dataset, evaluated strictly by whole-flight grouping (`StratifiedGroupKFold`) with train-only scaling and per-flight detection delay in seconds.
2. **Reinforcement Learning (Simulation):** Compare Q-learning and SARSA over 5 random seeds in a simulated 3D (`5x6x6`, altitude `z`, `x`, `y`) grid world with wind drift and 3D obstacles where a drone learns to land safely.

## Folder Structure
- `data/processed/`: Extracted CMU ALFA flight sequences (`46` labeled flights + `1` unlabeled flight excluded).
- `src/run.py`: Single entry point for window extraction, 5-fold GroupKFold tuning (Decision Tree, KNN, Random Forest, XGBoost GPU, PyTorch GPU ANN), test evaluation, plots, and RL.
- `src/rl_landing.py`: Simulated 8x8 wind-and-obstacle drone landing grid and Q-learning / SARSA trainer.
- `models/`: Saved `preprocess.joblib` and trained models.
- `results/`: Metrics CSVs, plots, checkpoints, and `run_log.jsonl`.
- `report.md`: Simple-word project report.
- `viva_notes.md`: 15 viva questions and answers.

## How to Run
```bash
python src/run.py
```
To ignore checkpoints and retrain from scratch:
```bash
python src/run.py --no-resume
```
