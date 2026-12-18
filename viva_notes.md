# Viva Questions & Answers: UAV Fault Detection & 3D Landing RL

## Q1. What problem does your project solve?
It detects engine and control-surface faults in fixed-wing UAVs from flight telemetry logs, and compares Q-learning and SARSA on a simulated 3D drone landing grid.

In detail, we extract 155 statistical and tracking-error features from 2-second causal flight windows across 46 CMU ALFA flights, evaluate five classifiers on unseen test flights, and measure both classification F1/recall and detection delay in seconds.

For example, if an engine fails mid-flight, the ANN flags the fault with a median delay of just `0.397` seconds.

---

## Q2. Why did you exclude one flight from the 47 ALFA sequences?
Because `carbonZ_2018-07-18-12-10-11_no_ground_truth` has zero `failure_status` labels, so using it would require guessing labels.

In detail, honesty rules forbid inventing labels. Keeping only the `46` flights with verified `failure_status` timestamps (`10` normal flights and `36` fault flights) guarantees every label is ground truth.

For example, `46` flights give `7,066` training windows and `2,172` test windows with real sensor and fault timestamps.

---

## Q3. Why must you split by whole flight (`GroupKFold`) instead of splitting random rows?
Randomly splitting sliding-window rows leaks nearly identical overlapping time steps from the same flight into both training and test sets.

In detail, adjacent 2-second windows (`0.5s` stride) share `75%` of their sensor readings. If one window is in train and the next is in test, models memorize that flight's altitude or battery level instead of learning fault behavior. Whole-flight `StratifiedGroupKFold` keeps all windows of a flight together.

For example, our `10` test flights were completely unseen during CV, feature scaling, and hyperparameter tuning.

---

## Q4. How did you prevent scaling leakage inside cross-validation?
We fit `SimpleImputer` and `StandardScaler` separately inside each CV fold using only that fold's training flights.

In detail, fitting `StandardScaler` once before CV would leak test-fold means and variances into training. Only after CV tuning finishes do we fit a final scaler on all 36 training flights to evaluate the 10 held-out test flights once.

For example, extreme accelerations from a test flight's crash never influence the normalization used during training.

---

## Q5. How did you combine multiple ROS sensor topics recorded at different frequencies?
We aligned all 8 topics onto a uniform `0.25`-second (`4 Hz`) grid per flight using backward-only `merge_asof`.

In detail, `nav_info-errors` logs around `25 Hz` while `imu-data` and `vfr_hud` log slower. Using `direction="backward"` ensures each `0.25s` timestamp reads only the most recent sensor packet already received (`<= t`), preventing future sensor packets from leaking backward.

For example, at `t = 10.00s`, the grid only sees an IMU packet from `9.95s`, never from `10.10s`.

---

## Q6. What are the most informative physical features for UAV fault detection?
Tracking errors (difference between commanded and measured roll, pitch, yaw, and airspeed), throttle, climb rate, and RC actuator outputs.

In detail, when an engine fails, airspeed and climb drop while throttle and pitch error rise; when an aileron or rudder jams, `roll_track_err` or `yaw_sin_err` diverges sharply from normal flight behavior.

For example, computing `mean`, `std`, `min`, `max`, and `delta` over 2 seconds captures both sudden jerks (`std`, `delta`) and sustained drift (`mean`).

---

## Q7. Why did ANN beat XGBoost and Random Forest on held-out test recall (`0.7247` vs `0.4273`)?
Because the ANN used class-weighted `BCEWithLogitsLoss` (`pos_weight = neg/pos`), pushing it to catch minority fault windows even on unseen fault types, whereas tuned tree models favored high precision.

In detail, only `15.2%` of training windows (`1,076 / 7,066`) are faults. Random Forest reached `0.9891` precision (`0.0013` false alarm rate) and XGBoost reached `0.9194` precision (`0.978s` mean delay), but both were conservative (`7/8` flights detected) compared to ANN (`8/8` flights detected, `0.7452` F1).

For example, in safety-critical aviation monitoring, missing a fault (`low recall`) is far more dangerous than a few extra warnings (`6.58%` false alarm rate).

---

## Q8. What is detection delay, and why is accuracy alone misleading here?
Detection delay is the time in seconds from the true failure start until the model outputs its first fault alert, while accuracy is inflated because `79%` of test windows are normal (`1,718 / 2,172`).

In detail, predicting "normal" on every single row would score `79.1%` accuracy yet catch zero faults. Measuring per-flight detection delay (`0.397s` median for ANN, `0.978s` mean for XGBoost) directly measures how fast a pilot or emergency system could react.

For example, catching an engine failure in `0.4s` gives the autopilot time to trigger an emergency landing path.

---

## Q9. How did you use the RTX 4060 GPU and enforce the time budget?
XGBoost ran with `tree_method="hist"` and `device="cuda"`, and the ANN trained in PyTorch on CUDA, bounded by a 100-minute timer and 15-trial Optuna early stopping.

In detail, Optuna stops each model's search as soon as 15 consecutive trials fail to improve validation F1, saving checkpoints and run logs to `results/`. The entire pipeline finished in `174.39` seconds (`< 3` minutes).

For example, Decision Tree stopped early at 16 trials (`21.43s`) instead of running wasteful redundant trials.

---

## Q10. Why did you make the RL drone landing grid 3D (`5 x 6 x 6`) instead of 2D?
A real drone moves in 3D space—longitude (`x`), latitude (`y`), and altitude (`z`)—and must descend around obstacles rather than just sliding sideways.

In detail, states are `(z, x, y)` from altitude `z=4` down to ground `z=0`, with 6 actions (`N, S, W, E, Down, Hover`), 3D building columns blocking lower altitudes, and off-pad ground crashes at `z=0`.

For example, the drone can fly *over* a height-2 obstacle at `z=3` before descending to the landing pad `(0, 5, 4)`.

---

## Q11. Is the 3D RL grid connected to real drone aerodynamics?
No, it is explicitly a **discrete grid simulation** used to study Q-learning vs SARSA under stochastic wind and obstacles.

In detail, continuous flight physics, lift, drag, and GPS noise are simplified into discrete grid steps and a `20%` eastward wind gust probability at `z >= 1`.

For example, the simulation teaches safe decision-making logic cleanly before any real hardware test.

---

## Q12. Why did SARSA outperform Q-learning in the 3D wind landing simulation (`63.64` vs `46.05` reward)?
Because SARSA is on-policy and accounts for random wind/exploration risk near tall 3D obstacles, whereas Q-learning assumes optimal greedy moves.

In detail, Q-learning learns a narrow path hugging obstacle edges because it updates using `max_a Q(s', a)`. When wind or epsilon exploration nudges the drone sideways, it hits a `-100` building or `-80` off-pad ground crash. SARSA updates using the actual next action `Q(s', a')` and learns a safer corridor (`79.6%` vs `73.0%` landing rate).

For example, SARSA stays higher longer before descending over the safe landing zone.

---

## Q13. Why average Q-learning and SARSA over 5 random seeds?
Because random wind gusts and epsilon-greedy exploration cause variance between single training runs.

In detail, running 5 fixed seeds (`42, 101, 202, 303, 404`) across 2,000 episodes each lets us plot mean reward and +/- 1 standard deviation bands, proving SARSA's advantage is consistent and not luck.

For example, a single lucky seed might reach the pad early, while 5 seeds reveal true average reliability (`79.6%` vs `73.0%`).

---

## Q14. Why use a 2-second window instead of single raw rows?
Single instantaneous rows cannot distinguish a normal turn from a stuck wing surface or sudden power drop.

In detail, a 2-second window (`8` samples at `4 Hz`) captures rate of change (`delta`) and oscillation/vibration (`std`), letting models see whether tracking error is shrinking normally or diverging continuously.

For example, a normal banked turn has high roll angle briefly, while a stuck aileron keeps `roll_track_err` high across the whole 2-second window.

---

## Q15. How would you improve fault detection and landing RL next?
Use a 1D-CNN or LSTM directly on raw aligned time steps for ML, and continuous-state Deep Q-Network / PPO with real aerodynamic dynamics for RL.

In detail, deep sequence models learn temporal patterns without fixed window summaries, and adding multi-class fault isolation (`engine` vs `aileron` vs `rudder`) would tell the emergency controller *which* surface failed.

For example, knowing it is an engine failure lets the autopilot immediately switch to a gliding landing trajectory.
