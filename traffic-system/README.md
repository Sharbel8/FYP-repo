# Smart Traffic Light Management System (SUMO + Machine Learning)

Final Year Project. A software-only system that simulates a 4-way signalised
intersection in **SUMO**, records exact traffic data into **MongoDB**, learns
traffic patterns with **machine learning**, and uses them to run a **smarter
traffic light**, all shown on a **Streamlit dashboard**.

> Hardware (camera, Arduino, LDR sensors) was removed from scope. The SUMO
> simulator now provides the data, with exact ground truth for every vehicle.
> Real-world deployment with a camera is listed as future work.

## What the project delivers

| Goal | How it is done |
|------|----------------|
| Vehicle counting | Every vehicle arriving on each approach (N/S/E/W) is counted per minute, by type (car, truck, bus, motorcycle) |
| Signal duration monitoring | Green/red seconds per approach per minute, phase, light state |
| Traffic pattern analysis | 14 simulated days: rush hours, quiet nights, quieter Saturdays, busy Sundays, plus ambulances, accidents, event surges and rainy days |
| Congestion measurement | Queue length, waiting time, road occupancy → congestion score → low / medium / high |
| Traffic pattern analysis (ML) | K-Means (unsupervised) groups 15-minute slots into patterns such as quiet, normal, busy and heavy congestion, without being told the time |
| ML prediction | Random Forest predicts next-minute congestion (classification) and next-minute arrivals (regression), tested on unseen days against a baseline |
| Smart traffic light | 4 controllers compared on identical traffic: fixed-time, SUMO actuated, our adaptive, our ML-assisted; ambulance priority |
| Scenarios | Weekday, rush hour, busy Sunday, ambulances, accident, event surge, rain (`simulation/scenarios.py`) |
| Dashboard | Live intersection view, patterns, ML results, controller comparison |

## Folder overview

| Folder | Role |
|--------|------|
| `simulation/network/` | SUMO intersection (`intersection.net.xml`), vehicle types, traffic-light programs |
| `simulation/` | Demand generator, TraCI data collector, controllers, runner |
| `preprocessing/` | Feature engineering (congestion score and labels) |
| `ml/` | Dataset building, training, live prediction |
| `database/` | MongoDB repositories |
| `dashboard/` | Streamlit app |
| `config/` | `settings.yaml` + `.env` overrides |
| `scripts/` | Command-line entry points (below) |
| `tests/` | Automated tests (`pytest`) |
| `data/`, `models/` | Generated datasets, results and trained models |

## Setup (Windows)

1. Install **SUMO 1.28** (`sumo-win64-1.28.0.msi`). The installer sets `SUMO_HOME`. Check in a new terminal: `echo %SUMO_HOME%`
2. Install **MongoDB Community** and make sure it is running.
3. In `traffic-system/`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m pytest
```

(On Windows, `.\.venv\Scripts\python.exe` replaces `python` in every command below.)

## Run the pipeline

```bash
python scripts/check_mongo.py               # 0. MongoDB OK?
python scripts/generate_dataset.py          # 1. simulate 14 days -> data/dataset.csv + MongoDB  (~10 min)
python scripts/train_models.py              # 2. train both ML models -> models/
python scripts/analyze_patterns.py          # 2b. K-Means traffic patterns -> models/patterns.json
python scripts/compare_controllers.py       # 3. all 7 scenarios x 4 lights, 3 seeds each (~1-2 h; --seeds 1 is quicker)
python scripts/import_comparison.py         #    or: load the ready-made data/comparison.csv into MongoDB
python scripts/compare_controllers.py --scenario ambulance          # one scenario
streamlit run dashboard/app.py              # 4. dashboard
```

### Jury demo

**Double-click `start_demo.bat`** (MongoDB must be running). It opens the dashboard in
the browser and SUMO-GUI with the morning rush hour; the dashboard's Live tab follows
the simulation by itself. `start_demo.bat adaptive` uses another controller.

By hand instead:

```bash
streamlit run dashboard/app.py                                        # terminal 1
python scripts/run_live_demo.py --controller ml --start-hour 7 --delay 150   # terminal 2
```

### Useful options

- `generate_dataset.py --days 28 --scale 1.1 --gui --no-mongo`
- `train_models.py --model xgboost` (or `lightgbm`, `random_forest`)
- `compare_controllers.py --scenario rush_hour --scale 1.2` (20% more traffic) `--seed 7`
- `generate_dataset.py --no-events` (plain traffic, no ambulances/accidents/surges/rain)
- Open `simulation/network/intersection.net.xml` in **NetEdit** to view or edit the intersection.

## Database collections

| Collection | Content |
|------------|---------|
| `detections` | Vehicles per approach per minute, by type |
| `signal_states` | Light state, phase, green/red seconds per approach per minute |
| `aggregates` | Full feature record per approach per minute (ML input) |
| `predictions` | Next-minute congestion + arrivals forecast per approach |
| `simulation_runs` | One summary per run (waiting time, queue, ...) for comparisons |
| `system_health` | Live heartbeat of the running simulation |
