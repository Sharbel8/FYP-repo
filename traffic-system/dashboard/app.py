"""Streamlit dashboard for the SUMO-based smart traffic light system.

Run with:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from config import get_settings  # noqa: E402
from dashboard.data import (  # noqa: E402
    APPROACHES,
    DashboardDataService,
    congestion_heatmap,
    hourly_pattern,
    load_csv,
    load_metrics,
)

APPROACH_NAMES = {"N": "North", "S": "South", "E": "East", "W": "West"}
LIGHT_ICON = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
LEVEL_ICON = {"low": "🟢 low", "medium": "🟠 medium", "high": "🔴 high"}
CONTROLLER_LABELS = {"fixed": "Fixed-time", "actuated": "Actuated (SUMO)",
                     "adaptive": "Adaptive (ours)", "ml": "ML-assisted (ours)"}


def controller_label(name: str | None) -> str:
    """'adaptive+priority' -> 'Adaptive (ours) + ambulance priority'."""
    if not name:
        return "?"
    base, _, extra = str(name).partition("+")
    label = CONTROLLER_LABELS.get(base, base)
    return f"{label} + ambulance priority" if extra else label

settings = get_settings()
st.set_page_config(page_title=settings.app.name, page_icon="🚦", layout="wide")


@st.cache_resource
def get_service() -> DashboardDataService | None:
    try:
        from database import (AggregateRepository, PredictionRepository, SimulationRunRepository,
                              SystemHealthRepository, get_database, ping)
        ping()
        db = get_database()
        return DashboardDataService(AggregateRepository(db), PredictionRepository(db),
                                    SimulationRunRepository(db), SystemHealthRepository(db))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=300)
def dataset_frame(run_id: str | None) -> pd.DataFrame:
    """Dataset for the pattern charts: a MongoDB run, or data/dataset.csv."""
    service = get_service()
    if service is not None and run_id:
        return service.run_frame(run_id)
    return load_csv(settings.simulation.path(settings.ml.dataset_path))


service = get_service()
st.title("🚦 Smart Traffic Light Management — SUMO Simulation")
if service is None:
    st.warning("MongoDB is not reachable: showing saved files only (no live view). Start MongoDB for the live tab.")

run_ids = service.run_ids() if service else []
live_tab, patterns_tab, ml_tab, compare_tab = st.tabs(
    ["Live intersection", "Traffic patterns", "ML models", "Controller comparison"]
)

# ------------------------------------------------------------------ LIVE
AUTO_RUN = "Newest live run (follows the demo automatically)"

with live_tab:
    if service is None:
        st.info("Start MongoDB to see the live intersection.")
    else:
        @st.fragment(run_every=settings.dashboard.refresh_seconds)
        def live_view() -> None:
            # The run list is re-read every few seconds, so a demo started after the
            # page opened appears by itself (no F5 needed).
            fresh = service.run_ids()
            live_runs = [r for r in fresh if r.startswith("live_")]
            if not live_runs:
                st.info("Waiting for a live demo… Start it with `start_demo.bat` "
                        "or `python scripts/run_live_demo.py`.")
                return
            choice = st.selectbox("Run", [AUTO_RUN, *live_runs], key="live_run_choice")
            live_run = live_runs[0] if choice == AUTO_RUN or choice not in live_runs else choice
            if choice == AUTO_RUN:
                st.caption(f"Showing `{live_run}`")
            beat = service.heartbeat() or {}
            metrics = beat.get("metrics", {})
            latest = service.latest_by_approach(live_run)
            if metrics.get("run_id") == live_run:
                # clock time of the newest minute (e.g. 07:33), not time since the start
                clock = pd.to_datetime(latest["window_end"]).max() if not latest.empty else None
                when = f"simulated clock {clock:%a %H:%M}" if clock is not None else "starting…"
                st.caption(f"Controller: **{controller_label(metrics.get('controller'))}** · {when} · "
                           f"{metrics.get('vehicles_in_network', 0)} vehicles on the roads")
            predictions = service.latest_predictions(live_run)
            cols = st.columns(4)
            for col, approach in zip(cols, APPROACHES):
                with col:
                    st.subheader(f"{APPROACH_NAMES[approach]}")
                    if approach not in latest.index:
                        st.write("waiting for data…")
                        continue
                    row = latest.loc[approach]
                    state = {0.0: "RED", 1.0: "YELLOW", 2.0: "GREEN"}.get(row["current_state_code"], "RED")
                    st.markdown(f"Light: {LIGHT_ICON[state]} {state.title()}")
                    st.metric("Vehicles / min", int(row["vehicle_count"]))
                    st.metric("Avg queue", f"{row['avg_queue']:.1f}")
                    st.metric("Avg wait (s)", f"{row['avg_waiting_time_s']:.1f}")
                    st.markdown(f"Now: {LEVEL_ICON.get(row['congestion_label'], row['congestion_label'])}")
                    pred = predictions.get(approach)
                    if pred:
                        st.markdown(f"Next min (ML): {LEVEL_ICON.get(pred['label'], pred['label'])} "
                                    f"({pred['probability']:.0%}) · ~{pred.get('predicted_vehicle_count', 0):.0f} cars")
            history = service.run_frame(live_run, limit=4 * 120)
            if not history.empty:
                left, right = st.columns(2)
                left.plotly_chart(px.line(history, x="window_end", y="vehicle_count", color="approach",
                                          title="Arriving vehicles per minute"), width="stretch")
                right.plotly_chart(px.line(history, x="window_end", y="avg_queue", color="approach",
                                           title="Average queue (stopped vehicles)"), width="stretch")

        live_view()

# -------------------------------------------------------------- PATTERNS
with patterns_tab:
    dataset_runs = [r for r in run_ids if r.startswith("dataset_")]
    chosen = st.selectbox("Dataset", dataset_runs or ["data/dataset.csv"], key="dataset_run")
    frame = dataset_frame(chosen if dataset_runs else None)
    if frame.empty:
        st.info("No dataset yet. Run `python scripts/generate_dataset.py`.")
    else:
        ends = pd.to_datetime(frame["window_end"], format="mixed")
        days = (ends - pd.Timedelta(seconds=1)).dt.date.nunique()
        a, b, c, d = st.columns(4)
        a.metric("Days simulated", days)
        b.metric("Vehicles counted", f"{int(frame['vehicle_count'].sum()):,}")
        c.metric("Records (approach × minute)", f"{len(frame):,}")
        d.metric("Congested minutes", f"{frame['congestion_label'].isin(['medium', 'high']).mean():.0%}")

        st.plotly_chart(px.line(hourly_pattern(frame), x="hour_of_day", y="vehicles_per_min", color="approach",
                                markers=True, title="Average traffic by hour of day",
                                labels={"hour_of_day": "Hour", "vehicles_per_min": "Vehicles per minute"}),
                        width="stretch")
        heat = congestion_heatmap(frame)
        st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="OrRd",
                                  labels={"x": "Hour", "y": "Day", "color": "Congested share"},
                                  title="When is the intersection congested? (share of medium/high minutes)"),
                        width="stretch")
        left, right = st.columns(2)
        classes = [c for c in ("count_car", "count_truck", "count_bus", "count_motorcycle", "count_emergency")
                   if c in frame]
        mix = frame[classes].sum().rename(lambda c: c.replace("count_", "")).reset_index()
        mix.columns = ["vehicle type", "vehicles"]
        left.plotly_chart(px.pie(mix, names="vehicle type", values="vehicles", title="Vehicle mix"),
                          width="stretch")
        green = frame.groupby(["hour_of_day", "approach"])["green_time_s"].mean().reset_index()
        right.plotly_chart(px.bar(green, x="hour_of_day", y="green_time_s", color="approach", barmode="group",
                                  title="Green time per minute (signal duration monitoring)",
                                  labels={"hour_of_day": "Hour", "green_time_s": "Green seconds / minute"}),
                           width="stretch")

    # ---- K-Means pattern discovery (unsupervised)
    st.divider()
    st.subheader("Traffic patterns found by K-Means")
    patterns = load_metrics(settings.simulation.path("models/patterns.json"))
    slots = load_csv(settings.simulation.path("data/patterns.csv"))
    if not patterns or slots.empty:
        st.info("No pattern analysis yet. Run `python scripts/analyze_patterns.py`.")
    else:
        k = patterns["chosen_k"]
        st.caption(f"K-Means grouped {patterns['slots']:,} slots of 15 minutes by traffic only "
                   "(vehicles, queue, waiting, congestion), without knowing the time or the day. "
                   f"It chose k = {k} (silhouette {patterns['silhouette_scores'][str(k)]:.2f}).")
        table = pd.DataFrame(patterns["clusters"])
        table = table.assign(share=(table["share_of_time"] * 100).round(0).astype(int).astype(str) + "%",
                             congested=(table["congested_share"] * 100).round(0).astype(int).astype(str) + "%")
        st.dataframe(table[["name", "share", "vehicles_per_min", "avg_queue", "avg_waiting_time_s", "congested",
                            "typical_hours", "most_common_day"]].rename(columns={
            "name": "Pattern", "share": "Share of time", "vehicles_per_min": "Vehicles / min",
            "avg_queue": "Avg queue", "avg_waiting_time_s": "Avg wait (s)", "congested": "Congested",
            "typical_hours": "Typical hours", "most_common_day": "Most common day"}).round(1),
            hide_index=True, width="stretch")

        names = [c["name"] for c in sorted(patterns["clusters"], key=lambda c: c["rank"])]
        typical = (slots.groupby(["day_of_week", "hour"])["pattern_rank"]
                   .agg(lambda s: s.mode().iloc[0]).unstack("hour"))
        typical.index = [("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[int(i)] for i in typical.index]
        n = len(names)
        palette = ["#d9d9d9", "#9ecae1", "#fd8d3c", "#d62728", "#7f0000", "#3f007d"][:n]
        scale = []
        for i, colour in enumerate(palette):
            scale += [[i / n, colour], [(i + 1) / n, colour]]
        heat = go.Figure(go.Heatmap(
            z=typical.values, x=list(typical.columns), y=list(typical.index), zmin=-0.5, zmax=n - 0.5,
            colorscale=scale, customdata=[[names[int(v)] for v in row] for row in typical.values],
            hovertemplate="%{y} %{x}:00 · %{customdata}<extra></extra>",
            colorbar={"tickvals": list(range(n)), "ticktext": names, "title": "Pattern"}))
        heat.update_layout(title="Most common pattern by day and hour (found without being told the time)",
                           xaxis_title="Hour", yaxis={"autorange": "reversed"})
        left, right = st.columns([2, 1])
        left.plotly_chart(heat, width="stretch")
        sil = pd.DataFrame([{"k": int(k_), "silhouette": v} for k_, v in patterns["silhouette_scores"].items()])
        right.plotly_chart(px.line(sil, x="k", y="silhouette", markers=True,
                                   title="Choosing k: silhouette score (higher = clearer groups)"),
                           width="stretch")

# -------------------------------------------------------------------- ML
with ml_tab:
    metrics = load_metrics(settings.simulation.path(settings.ml.metrics_path))
    if not metrics:
        st.info("No trained model yet. Run `python scripts/train_models.py`.")
    else:
        cong, demand = metrics["congestion"], metrics["demand"]
        st.caption(f"Model {metrics['model_version']} · trained on {metrics['train_rows']:,} rows · "
                   f"tested on {metrics['test_rows']:,} rows from unseen days {', '.join(metrics.get('test_days', []))}")
        st.subheader("Congestion forecast (next minute: low / medium / high)")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{cong['accuracy']:.1%}", f"{cong['accuracy'] - cong['baseline_accuracy']:+.1%} vs baseline")
        b.metric("Macro F1", f"{cong['macro_f1']:.2f}", f"{cong['macro_f1'] - cong['baseline_macro_f1']:+.2f} vs baseline")
        c.metric("Baseline accuracy", f"{cong['baseline_accuracy']:.1%}", help="'Next minute = this minute'")
        d.metric("Test windows", f"{sum(cong['class_counts_test'].values()):,}")
        left, right = st.columns(2)
        cm = pd.DataFrame(cong["confusion_matrix"], index=[f"true {l}" for l in cong["labels"]],
                          columns=[f"pred {l}" for l in cong["labels"]])
        left.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix"),
                          width="stretch")
        imp = pd.DataFrame(cong["top_features"], columns=["feature", "importance"])
        right.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="Most useful features")
                           .update_yaxes(autorange="reversed"), width="stretch")
        st.subheader("Demand forecast (vehicles arriving next minute)")
        a, b, c = st.columns(3)
        a.metric("Mean absolute error", f"{demand['mae']:.2f} vehicles",
                 f"{demand['mae'] - demand['baseline_mae']:+.2f} vs baseline", delta_color="inverse")
        b.metric("RMSE", f"{demand['rmse']:.2f}")
        c.metric("R²", f"{demand['r2']:.2f}")

# ------------------------------------------------------------ COMPARISON
with compare_tab:
    comp = service.comparison() if service else pd.DataFrame()
    if comp.empty:
        comp = load_csv(settings.simulation.path("data/comparison.csv"))
    if comp.empty or "scenario" not in comp:
        st.info("No comparison yet. Run `python scripts/compare_controllers.py`.")
    else:
        titles = comp.drop_duplicates("scenario").set_index("scenario")
        scenario = st.selectbox("Scenario", list(titles.index),
                                format_func=lambda s: titles.loc[s].get("title", s) if "title" in titles else s)
        if "description" in titles and isinstance(titles.loc[scenario].get("description"), str):
            st.caption(titles.loc[scenario]["description"])
        view = comp[comp["scenario"] == scenario].copy()
        view["Controller"] = view["controller"].map(controller_label)
        rank = {c: i for i, c in enumerate(CONTROLLER_LABELS)}
        view["_order"] = view["controller"].map(lambda c: (rank.get(str(c).split("+")[0], 9), "+" in str(c)))
        view = view.sort_values("_order").reset_index(drop=True)

        fixed = view.loc[view["controller"] == "fixed", "avg_waiting_time_s"]
        best = view.loc[view["avg_waiting_time_s"].astype(float).idxmin()]
        if not fixed.empty and float(fixed.iloc[0]) > 0:
            saving = 1 - float(best["avg_waiting_time_s"]) / float(fixed.iloc[0])
            st.success(f"**{best['Controller']}** cuts average waiting time by **{saving:.0%}** compared with "
                       f"the fixed-time light ({float(fixed.iloc[0]):.1f} s → {float(best['avg_waiting_time_s']):.1f} s).")
        left, right = st.columns(2)
        bar_args = {}
        if {"wait_min_s", "wait_max_s"} <= set(view.columns) and view["wait_max_s"].notna().all():
            avg = view["avg_waiting_time_s"].astype(float)
            bar_args = {"error_y": view["wait_max_s"].astype(float) - avg,
                        "error_y_minus": avg - view["wait_min_s"].astype(float)}
            seeds = int(float(view["seeds"].iloc[0])) if "seeds" in view else 1
            st.caption(f"Average of {seeds} runs with different random traffic; the thin lines show the lowest and highest run.")
        left.plotly_chart(px.bar(view, x="Controller", y="avg_waiting_time_s", color="Controller", text_auto=".1f",
                                 title="Average waiting time per vehicle (s)", **bar_args), width="stretch")
        right.plotly_chart(px.bar(view, x="Controller", y="avg_queue", color="Controller", text_auto=".2f",
                                  title="Average queue length (vehicles)"), width="stretch")

        amb = view.dropna(subset=["emergency_avg_waiting_time_s"]) if "emergency_avg_waiting_time_s" in view else view.iloc[0:0]
        amb = amb[pd.to_numeric(amb["emergency_vehicles_completed"], errors="coerce").fillna(0) > 0] if not amb.empty else amb
        if not amb.empty:
            st.subheader("🚑 Ambulances")
            a, b = st.columns(2)
            a.plotly_chart(px.bar(amb, x="Controller", y="emergency_avg_waiting_time_s", color="Controller",
                                  text_auto=".1f", title="Average time an ambulance waits at the light (s)"),
                           width="stretch")
            b.plotly_chart(px.bar(amb, x="Controller", y="emergency_avg_time_loss_s", color="Controller",
                                  text_auto=".1f", title="Average delay per ambulance trip (s)"), width="stretch")

        columns = [c for c in ("Controller", "avg_waiting_time_s", "p95_waiting_time_s", "avg_time_loss_s",
                               "avg_queue", "max_queue", "vehicles_completed", "emergency_avg_waiting_time_s",
                               "waiting_vs_fixed_pct") if c in view]
        st.dataframe(view[columns].rename(columns={
            "avg_waiting_time_s": "Avg wait (s)", "p95_waiting_time_s": "95% wait less than (s)",
            "avg_time_loss_s": "Avg delay (s)", "avg_queue": "Avg queue", "max_queue": "Max queue",
            "vehicles_completed": "Vehicles", "emergency_avg_waiting_time_s": "Ambulance wait (s)",
            "waiting_vs_fixed_pct": "Wait vs fixed (%)"}), hide_index=True, width="stretch")

        summary = comp.copy()
        summary["Controller"] = summary["controller"].map(controller_label)
        pivot = summary.pivot_table(index="title" if "title" in summary else "scenario", columns="Controller",
                                    values="avg_waiting_time_s", aggfunc="first")
        st.subheader("All scenarios: average waiting time (s)")
        st.dataframe(pivot.round(1), width="stretch")
