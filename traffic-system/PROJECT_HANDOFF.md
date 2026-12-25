# Smart Traffic Light FYP: Handoff (SUMO version)

Share this file with your partner. Paste the **Master Prompt** into a new Cursor chat to stay aligned.

## Master Prompt (paste into Cursor first)

```
I am working on a Final Year Project: "Smart AI Traffic Light Management System
Using SUMO Simulation and Machine Learning".

The project is SOFTWARE ONLY. All hardware (camera, Arduino, LDR sensors, YOLO
on a live camera) was removed from scope and is future work.

PIPELINE
1. SUMO simulates a 4-way intersection (simulation/network/intersection.net.xml,
   approaches N/S/E/W, junction id "C", 2 lanes per approach).
2. simulation/demand.py generates traffic with daily patterns (rush hours,
   quieter Saturdays, BUSY Sundays) and events (ambulances, accidents that block
   a lane, event surges, rain) -> route files. simulation/scenarios.py defines
   7 named test scenarios.
3. simulation/collector.py reads SUMO via TraCI every second and produces one
   record per approach per 60 s window: vehicle counts by type, throughput,
   queue, waiting time, occupancy, speed, green/red seconds, congestion
   score/label (preprocessing/features.py).
4. Records go to MongoDB (detections, signal_states, aggregates) and to
   data/dataset.csv.
5. ml/ trains a Random Forest classifier (next-minute congestion low/medium/high)
   and a regressor (next-minute arrivals), tested on unseen whole days against
   a persistence baseline. Metrics in models/metrics.json.
   ml/patterns.py runs K-Means (unsupervised) on 15-minute intersection slots
   to discover traffic patterns (quiet, normal, busy, heavy congestion);
   k chosen by silhouette score. Output models/patterns.json, data/patterns.csv.
6. simulation/controllers.py: fixed, actuated (SUMO built-in), adaptive
   (queue-based, ours: compares stopped cars with stopped cars, so slow traffic
   in rain does not hold a green), ml (adaptive + ML forecasts). EmergencyPriority wraps
   any controller to give ambulances green early (on by default for adaptive/ml).
   scripts/compare_controllers.py runs every scenario under all four lights on
   identical traffic, averaged over 3 random seeds, and compares waiting time,
   queues and ambulance delay.
7. dashboard/app.py (Streamlit): live intersection, traffic patterns, ML
   results, controller comparison.

STACK: Python 3.12+, SUMO 1.28 (traci, sumolib), MongoDB (pymongo), pandas,
scikit-learn (+ optional xgboost/lightgbm), Streamlit, Plotly, pytest.

RULES: modular code, settings in config/settings.yaml and .env (no hardcoded
values), logging instead of print, docstrings, every module covered by tests
(tests/, mongomock for the DB, real SUMO for tests/test_simulation.py).
```

## Commands

```bash
python scripts/check_mongo.py
python scripts/generate_dataset.py          # 14 simulated days
python scripts/train_models.py
python scripts/analyze_patterns.py
python scripts/compare_controllers.py        # all 7 scenarios
streamlit run dashboard/app.py
python scripts/run_live_demo.py --controller ml --start-hour 7    # jury demo with SUMO-GUI
```

## History

- Jul–Sep 2026: hardware + computer vision design (camera, YOLO, tracking, Arduino LDR timing), steps 1–9 built.
- Nov 2026: hardware dropped. SUMO chosen as the data source (exact ground truth).
- Dec 2026: code restructured around SUMO. Hardware modules removed (they remain in git history on the old branches).
- Dec 2026: adaptive rule changed to queue-vs-queue (fixes rain); results averaged over 3 seeds; one-click start_demo.bat.
- Dec 2026: scenarios added: busy Sundays, ambulance priority, accidents, event surges, rain.
