# -*- coding: utf-8 -*-
"""FloodGuard Bénin — tableau de bord Streamlit.

Lancement :
    streamlit run app.py
"""

from __future__ import annotations

import json

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from src.alerts.levels import ACTION_BY_LEVEL, level_for
from src.alerts.manager import AlertManager, utc_now
from src.alerts.sms import available_languages, render_sms
from src.config import (
    CAT_FEATURES,
    COMMUNES,
    DASHBOARD_JSON,
    FEATURE_COLS,
    LANDCOVER_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
    SHAP_PATH,
    SHAP_ZONE_PATH,
    SIM_SAMPLE_PATH,
)
from src.features.engineering import apply_rain_scenario
from src.models.ensemble import predict_ensemble
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="FloodGuard Bénin",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

LG_CSS = """
<style>
    .block-container { padding-top: 1.2rem; }
    .fg-hero {
        background: linear-gradient(120deg, #0e7490 0%, #1d4ed8 60%, #312e81 100%);
        border-radius: 18px; padding: 22px 26px; margin-bottom: 14px;
        box-shadow: 0 10px 30px rgba(14,116,144,.25);
    }
    .fg-hero h1 { margin: 0; font-size: 1.9rem; color: #fff; }
    .fg-hero p { margin: 4px 0 0; color: #cffafe; font-size: .92rem; }
    .fg-pill {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: .72rem; font-weight: 700; letter-spacing: .03em;
        background: rgba(255,255,255,.15); color: #fff; margin-right: 6px;
    }
</style>
"""
st.markdown(LG_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Préparation des données et du modèle FloodGuard…")
def bootstrap() -> bool:
    needed = [
        PREDICTIONS_PATH,
        MODEL_PATH,
        METRICS_PATH,
        SHAP_PATH,
        DASHBOARD_JSON,
        SIM_SAMPLE_PATH,
    ]
    if not all(p.exists() for p in needed):
        run_pipeline(verbose=False)
    return True


@st.cache_data(show_spinner="Calcul du scénario…")
def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(PREDICTIONS_PATH)


@st.cache_data(show_spinner="Calcul du scénario…")
def load_simulation_sample() -> pd.DataFrame:
    if not SIM_SAMPLE_PATH.exists():
        df = pd.read_parquet(PREDICTIONS_PATH)
        cols = (
            ["lat", "lon", "department", "commune"]
            + FEATURE_COLS
            + CAT_FEATURES
            + ["target", "risk_score"]
        )
        df[cols].sample(n=min(6000, len(df)), random_state=7).reset_index(drop=True).to_parquet(
            SIM_SAMPLE_PATH, index=False
        )
    return pd.read_parquet(SIM_SAMPLE_PATH)


@st.cache_data(show_spinner="Calcul du scénario…")
def predict_scenario(rain_delta: float) -> np.ndarray:
    sample = load_simulation_sample()
    bundle = joblib.load(MODEL_PATH)
    scenario = apply_rain_scenario(sample, rain_delta)
    return predict_ensemble(bundle, scenario, threads=4)["blend"]


LEVEL_COLORS = {
    "Alerte Rouge": "#ef4444",
    "Vigilance Orange": "#f59e0b",
    "Vigilance Jaune": "#eab308",
    "Risque Faible": "#10b981",
}


bootstrap()
df = load_predictions()
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
shap_items = json.loads(SHAP_PATH.read_text(encoding="utf-8"))
shap_zone_items = (
    json.loads(SHAP_ZONE_PATH.read_text(encoding="utf-8")) if SHAP_ZONE_PATH.exists() else {}
)
all_depts = sorted(df["department"].unique())
best_threshold = float(metrics["best_threshold_f2"])

# ----------------------------- Sidebar -----------------------------
st.sidebar.markdown("## ⚙️ Paramètres de crise")
threshold = st.sidebar.slider(
    "Seuil de déclenchement d'alerte",
    min_value=0.05,
    max_value=0.95,
    value=float(round(best_threshold, 2)),
    step=0.01,
    help="Un pixel est en alerte si son score de risque dépasse ce seuil.",
)
selected_depts = st.sidebar.multiselect("Départements cibles", all_depts, default=all_depts)
rain_delta = st.sidebar.slider(
    "Scénario pluie (anomalie CHIRPS)",
    min_value=-50,
    max_value=150,
    value=0,
    step=5,
    format="%+d%%",
    help="Décale la pluie (moyenne, max, lags, cumuls) et l'anomalie, puis relance le modèle.",
)
show_heat = st.sidebar.checkbox("Afficher la densité de risque (heatmap)", value=True)
show_points = st.sidebar.checkbox("Afficher les points en alerte", value=True)

st.sidebar.divider()
st.sidebar.markdown("### 📱 Alertes SMS")
sms_language = st.sidebar.selectbox(
    "Langue du message",
    available_languages(),
    index=0,
    help="Modèles français, fon, yoruba et dendi (brouillons à valider par des locuteurs natifs).",
)

st.sidebar.divider()
st.sidebar.markdown("### 🤖 Modèle")
st.sidebar.markdown(
    f"""
    - **Ensemble** : LightGBM 35% · XGBoost 35% · CatBoost 30%
    - **Validation** : GroupKFold spatial (blocs ~10 km)
    - **ROC-AUC hors-graphe** : `{metrics['roc_auc_oof']:.3f}`
    - **PR-AUC** : `{metrics.get('average_precision', 0):.3f}`
    - **Brier (calibré)** : `{metrics.get('brier', 0):.3f}`
    - **Seuil optimal F2** : `{best_threshold:.3f}` (F2 = `{metrics['f2_score']:.3f}`)
    - **Échantillons** : `{metrics['n_samples']:,}` pixels
    """
)
st.sidebar.caption("FloodGuard Bénin — Deep Learning IndabaX Bénin 2026 · Défi 1 Résilience climatique")

# ----------------------------- Filtrage + scénario -----------------------------
use_scenario = rain_delta != 0
if use_scenario:
    base = load_simulation_sample()
    scores = predict_scenario(float(rain_delta))
else:
    base = df
    scores = df["risk_score"].to_numpy()

work = base.copy()
work["score"] = scores
work["level"] = [level_for(float(s), threshold) for s in scores]
work["action"] = work["level"].map(ACTION_BY_LEVEL)
if selected_depts:
    work = work[work["department"].isin(selected_depts)]
else:
    work = work.iloc[0:0]

# ----------------------------- Hero -----------------------------
st.markdown(
    f"""
    <div class="fg-hero">
        <h1>🌊 FloodGuard Bénin</h1>
        <p>Système d'alerte précoce aux inondations par IA — prédiction à 3-7 jours, explicabilité SHAP et simulation de crise.</p>
        <div style="margin-top:10px">
            <span class="fg-pill">GeoAI Ensemble</span>
            <span class="fg-pill">ROC-AUC {metrics['roc_auc_oof']:.3f}</span>
            <span class="fg-pill">PR-AUC {metrics.get('average_precision', 0):.3f}</span>
            <span class="fg-pill">F2 {metrics['f2_score']:.3f}</span>
            <span class="fg-pill">GroupKFold spatial</span>
            <span class="fg-pill">{'Scénario pluie ' + f'{rain_delta:+d}%' if use_scenario else 'Situation nominale'}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if work.empty:
    st.warning("Aucun département sélectionné. Choisis au moins un département dans la barre latérale.")
    st.stop()

if use_scenario:
    st.caption(
        "Scénario de crise calculé en direct par le modèle sur un échantillon représentatif de 6 000 pixels."
    )

# ----------------------------- KPI -----------------------------
n_total = len(work)
alert_mask = work["score"] >= threshold
n_alert = int(alert_mask.sum())
avg_score = float(work["score"].mean())
commune_table = (
    work.groupby(["commune", "department"])
    .agg(
        risk_mean=("score", "mean"),
        risk_max=("score", "max"),
        pct_alert=("score", lambda s: float((s >= threshold).mean())),
        n_points=("score", "size"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        twi=("twi", "mean"),
        slope=("slope", "mean"),
    )
    .reset_index()
)
pop_by_commune = {c[0]: c[4] for c in COMMUNES}
commune_table["population"] = (
    commune_table["commune"].map(pop_by_commune).fillna(50000).astype(int)
)
commune_table["level"] = [level_for(float(s), threshold) for s in commune_table["risk_mean"]]
commune_table["action"] = commune_table["level"].map(ACTION_BY_LEVEL)
commune_table["percentage"] = (commune_table["risk_mean"] * 100).round(1)
commune_table = commune_table.sort_values("risk_mean", ascending=False)
pop_at_risk = int(commune_table.loc[commune_table["risk_mean"] >= threshold, "population"].sum())
red_communes = int((commune_table["risk_mean"] >= threshold + 0.15).sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Points analysés", f"{n_total:,}".replace(",", " "))
c2.metric("Points en alerte", f"{n_alert:,}".replace(",", " "))
c3.metric("Score moyen", f"{avg_score:.1%}")
c4.metric("Communes en alerte rouge", f"{red_communes} / {len(commune_table)}")
c5.metric("Population exposée", f"{pop_at_risk:,}".replace(",", " "))

st.divider()

tab_map, tab_analysis, tab_model = st.tabs(
    ["🗺️ Carte & alertes", "📊 Analyse spatiale", "🤖 Modèle & explicabilité"]
)

# ----------------------------- Onglet Carte -----------------------------
with tab_map:
    left, right = st.columns([2.1, 1])
    with left:
        st.subheader("Carte des zones à risque")
        m = folium.Map(
            location=[9.3077, 2.3158],
            zoom_start=7,
            tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
            attr="&copy; OpenStreetMap &copy; CARTO",
        )

        if show_heat and len(work) > 0:
            heat_sample = work.sample(n=min(4000, len(work)), random_state=42)
            heat_data = [
                [float(r.lat), float(r.lon), float(r.score)] for r in heat_sample.itertuples()
            ]
            HeatMap(heat_data, radius=13, blur=18, min_opacity=0.25, name="Densité de risque").add_to(m)

        if show_points:
            alert_pts = work[work["score"] >= threshold].sort_values("score", ascending=False)
            if len(alert_pts) > 900:
                alert_pts = alert_pts.sample(n=900, random_state=42)
            fg_points = folium.FeatureGroup(name="Points en alerte")
            for r in alert_pts.itertuples():
                color = LEVEL_COLORS[level_for(float(r.score), threshold)]
                folium.CircleMarker(
                    location=[float(r.lat), float(r.lon)],
                    radius=3.5,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.75,
                    weight=0.5,
                    popup=folium.Popup(
                        f"<b>{r.commune}</b> ({r.department})<br>"
                        f"Risque : <b>{r.score:.1%}</b><br>"
                        f"TWI : {r.twi:.1f} · Pente : {r.slope:.1f}°<br>"
                        f"Sol : {LANDCOVER_LABELS.get(str(r.landcover), 'Autre')}",
                        max_width=240,
                    ),
                ).add_to(fg_points)
            fg_points.add_to(m)

        folium.LayerControl(collapsed=True).add_to(m)
        st_folium(m, use_container_width=True, height=540, returned_objects=[])

    with right:
        st.subheader("🚨 Alerte SMS simulée")
        top = commune_table.iloc[0]
        sms = render_sms(
            top["commune"],
            float(top["risk_mean"]),
            top["level"],
            language=sms_language,
            action=top["action"],
        )
        st.code(sms, language=None)
        st.caption(
            "Message prêt pour diffusion SMS en langue locale, sans smartphone ni internet. "
            "Le score est recalculé en direct si tu modifies le scénario pluie ou le seuil."
        )

        with st.expander("🛡️ Anti-fatigue d'alerte (hystérésis + cooldown)"):
            manager = AlertManager()
            now = utc_now()
            decisions = []
            for r in commune_table.itertuples():
                ev = manager.evaluate(
                    r.commune,
                    float(r.risk_mean),
                    threshold,
                    language=sms_language,
                    department=r.department,
                    now=now,
                    dry_run=True,
                )
                decisions.append(
                    {
                        "Commune": r.commune,
                        "Niveau": ev["level"],
                        "Score (%)": round(float(r.risk_mean) * 100, 1),
                        "SMS": "Oui" if ev["should_send"] else "Non",
                        "Motif": ev["reason"],
                    }
                )
            st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True, height=260)
            st.caption(
                "Simulation à l'instant présent : le cooldown (12 h par défaut) bloque les rappels "
                "trop fréquents, l'escalade passe immédiatement. Réglages dans configs/config.yaml."
            )

        st.subheader("Répartition des niveaux")
        level_counts = work["level"].value_counts().reindex(
            ["Alerte Rouge", "Vigilance Orange", "Vigilance Jaune", "Risque Faible"], fill_value=0
        )
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=level_counts.index,
                    values=level_counts.values,
                    hole=0.55,
                    marker={"colors": [LEVEL_COLORS[k] for k in level_counts.index]},
                    textinfo="percent",
                )
            ]
        )
        fig_donut.update_layout(
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            height=240,
            showlegend=True,
            legend={"orientation": "h", "y": -0.1},
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_donut, width="stretch")

    st.subheader("Registre d'alertes par commune")
    display = commune_table[
        ["commune", "department", "percentage", "level", "population", "twi", "slope", "action"]
    ].copy()
    display.columns = [
        "Commune",
        "Département",
        "Score risque (%)",
        "Statut",
        "Population",
        "TWI moyen",
        "Pente moyenne",
        "Plan d'action recommandé",
    ]
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        height=380,
        column_config={
            "Score risque (%)": st.column_config.ProgressColumn(
                "Score risque (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
            ),
            "Population": st.column_config.NumberColumn("Population", format="%d"),
        },
    )
    st.download_button(
        "⬇️ Exporter les alertes (CSV)",
        data=commune_table.to_csv(index=False).encode("utf-8"),
        file_name="floodguard_alertes_communes.csv",
        mime="text/csv",
    )

# ----------------------------- Onglet Analyse -----------------------------
with tab_analysis:
    st.subheader("Risque moyen par département")
    dept_agg = (
        work.groupby("department")
        .agg(risk_mean=("score", "mean"), alert_share=("score", lambda s: float((s >= threshold).mean())))
        .reset_index()
        .sort_values("risk_mean", ascending=True)
    )
    fig_dept = px.bar(
        dept_agg,
        x="risk_mean",
        y="department",
        orientation="h",
        color="risk_mean",
        color_continuous_scale=["#10b981", "#eab308", "#f59e0b", "#ef4444"],
        range_color=[0, 1],
        labels={"risk_mean": "Score de risque moyen", "department": ""},
        text=dept_agg["risk_mean"].map(lambda v: f"{v:.1%}"),
    )
    fig_dept.update_layout(
        height=420,
        coloraxis_showscale=False,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_dept, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Distribution du score de risque")
        hist_df = work.sample(n=min(20000, len(work)), random_state=0)
        fig_hist = px.histogram(
            hist_df,
            x="score",
            nbins=50,
            color="level",
            color_discrete_map=LEVEL_COLORS,
            labels={"score": "Score de risque", "level": "Niveau", "count": "Pixels"},
        )
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#ef4444", annotation_text="Seuil d'alerte")
        fig_hist.update_layout(
            height=380,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_hist, width="stretch")

    with col_b:
        st.subheader("Risque selon l'occupation du sol")
        box_df = work.copy()
        box_df["Type de sol"] = box_df["landcover"].map(LANDCOVER_LABELS).fillna("Autre")
        fig_box = px.box(
            box_df,
            x="Type de sol",
            y="score",
            color="Type de sol",
            labels={"score": "Score de risque"},
        )
        fig_box.add_hline(y=threshold, line_dash="dash", line_color="#ef4444")
        fig_box.update_layout(
            height=380,
            showlegend=False,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_box, width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Anomalie de pluie et risque prédit")
        scatter_df = work.sample(n=min(5000, len(work)), random_state=1)
        fig_scatter = px.scatter(
            scatter_df,
            x="precip_anomaly",
            y="score",
            color="department",
            opacity=0.55,
            labels={"precip_anomaly": "Anomalie de pluie (z-score CHIRPS)", "score": "Score de risque"},
        )
        fig_scatter.update_layout(
            height=400,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_scatter, width="stretch")
    with col_d:
        st.subheader("Cumul de pluie 14 jours (saturation des sols)")
        sat_df = work.sample(n=min(5000, len(work)), random_state=2)
        fig_sat = px.scatter(
            sat_df,
            x="precip_cum14",
            y="score",
            color="level",
            color_discrete_map=LEVEL_COLORS,
            opacity=0.55,
            labels={"precip_cum14": "Cumul pluie 14 jours (mm)", "score": "Score de risque", "level": "Niveau"},
        )
        fig_sat.update_layout(
            height=400,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_sat, width="stretch")

# ----------------------------- Onglet Modèle -----------------------------
with tab_model:
    st.subheader("Performance de l'ensemble")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("ROC-AUC (hors-graphe)", f"{metrics['roc_auc_oof']:.3f}")
    m2.metric("PR-AUC", f"{metrics.get('average_precision', 0):.3f}")
    m3.metric("F2-score", f"{metrics['f2_score']:.3f}")
    m4.metric("Précision", f"{metrics['precision']:.3f}")
    m5.metric("Rappel", f"{metrics['recall']:.3f}")
    m6.metric("Brier (calibré)", f"{metrics.get('brier', 0):.3f}")

    cal = metrics.get("calibration", {})
    st.caption(
        f"Calibration : {cal.get('method', 'n/a')} — Brier {cal.get('brier_before', 0):.3f} → "
        f"{cal.get('brier_after', 0):.3f}, ECE {cal.get('ece_before', 0):.3f} → {cal.get('ece_after', 0):.3f}."
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Courbe ROC (prédictions hors-graphe)**")
        roc = metrics["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="Ensemble",
                       line={"color": "#06b6d4", "width": 3})
        )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
                       line={"dash": "dash", "color": "#64748b"})
        )
        fig_roc.update_layout(
            height=360,
            xaxis_title="Faux positifs",
            yaxis_title="Vrais positifs",
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_roc, width="stretch")

    with col_r:
        st.markdown("**Courbe Précision-Rappel (classes déséquilibrées)**")
        pr = metrics.get("pr_curve", {})
        fig_pr = go.Figure()
        if pr.get("recall"):
            fig_pr.add_trace(
                go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines",
                           name=f"PR-AUC {metrics.get('average_precision', 0):.3f}",
                           line={"color": "#0e7490", "width": 3})
            )
            fig_pr.add_hline(
                y=metrics.get("prevalence", 0.0), line_dash="dash", line_color="#64748b",
                annotation_text="Prévalence",
            )
        fig_pr.update_layout(
            height=360,
            xaxis_title="Rappel",
            yaxis_title="Précision",
            xaxis={"range": [0, 1]},
            yaxis={"range": [0, 1.02]},
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pr, width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("**Courbe de fiabilité (calibration)**")
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Parfaite",
                       line={"dash": "dash", "color": "#64748b"})
        )
        for key, color, name in (
            ("curve_before", "#94a3b8", f"Avant (Brier {cal.get('brier_before', 0):.3f})"),
            ("curve_after", "#0e7490", f"Après (Brier {cal.get('brier_after', 0):.3f})"),
        ):
            curve = cal.get(key) or {}
            if curve.get("prob_pred"):
                fig_cal.add_trace(
                    go.Scatter(x=curve["prob_pred"], y=curve["prob_true"], mode="lines+markers",
                               name=name, line={"color": color, "width": 2})
                )
        fig_cal.update_layout(
            height=360,
            xaxis_title="Probabilité prédite",
            yaxis_title="Fréquence observée",
            xaxis={"range": [0, 1]},
            yaxis={"range": [0, 1]},
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cal, width="stretch")

    with col_d:
        st.markdown("**Matrice de confusion (seuil F2 optimal)**")
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Prédit non inondé", "Prédit inondé"],
                y=["Réel non inondé", "Réel inondé"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(
            height=360,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cm, width="stretch")

    if metrics.get("family_metrics"):
        st.subheader("Comparaison des modèles (prédictions hors-graphe)")
        fam_df = pd.DataFrame(metrics["family_metrics"]).T.reset_index()
        fam_df.columns = ["Modèle", "ROC-AUC", "PR-AUC", "Brier"]
        st.dataframe(fam_df, width="stretch", hide_index=True)

    if metrics.get("zone_metrics"):
        st.subheader("Métriques par zone climatique")
        zone_df = pd.DataFrame(metrics["zone_metrics"]).T.reset_index()
        zone_df.columns = [
            "Zone", "Pixels", "Prévalence", "ROC-AUC", "PR-AUC", "Brier",
            "Rappel au seuil", "Précision au seuil",
        ]
        st.dataframe(zone_df, width="stretch", hide_index=True)

    st.subheader("Facteurs déterminants (SHAP)")
    shap_choices = ["Global"] + list(shap_zone_items.keys())
    shap_choice = st.selectbox("Zone analysée", shap_choices, index=0)
    items_choice = shap_items if shap_choice == "Global" else shap_zone_items[shap_choice]
    shap_df = pd.DataFrame(items_choice).sort_values("importance")
    fig_shap = px.bar(
        shap_df,
        x="importance",
        y="label",
        orientation="h",
        color="share",
        color_continuous_scale="Tealgrn",
        labels={"importance": "Importance SHAP moyenne (|valeur|)", "label": "", "share": "Part"},
        text=shap_df["share"].map(lambda v: f"{v:.0%}"),
    )
    fig_shap.update_layout(
        height=380,
        coloraxis_showscale=False,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_shap, width="stretch")

    st.subheader("Validation spatiale par fold")
    fold_df = pd.DataFrame(metrics["folds"])
    fold_columns = {
        "fold": "Fold",
        "n_train": "Pixels entraînement",
        "n_val": "Pixels validation",
        "roc_auc": "ROC-AUC",
        "average_precision": "PR-AUC",
        "brier": "Brier",
    }
    fold_df = fold_df.rename(columns=fold_columns)[
        [fold_columns[c] for c in fold_columns if c in fold_df.columns]
    ]
    st.dataframe(fold_df, width="stretch", hide_index=True)

    with st.expander("Méthodologie & limites"):
        st.markdown(
            """
            - **Données** : CHIRPS v3 (pluie), HydroSHEDS (relief, drainage), ESA WorldCover (occupation du sol),
              Global Flood Database (vérité terrain), Copernicus EMS (retours d'urgence).
            - **Features** : accumulation d'écoulement, pente, TWI, HAND (hauteur au-dessus du lit),
              distance au cours d'eau, pluie moyenne / maximale / anomalie, lags J-1, J-3, J-7, J-14
              et cumuls 3 / 7 / 14 jours, occupation du sol.
            - **Modèle** : ensemble LightGBM + XGBoost + CatBoost (blending 35 / 35 / 30), validation
              `GroupKFold` sur des blocs spatiaux de ~10 km pour éviter la fuite de données entre pixels voisins.
            - **Calibration** : régression isotone apprise sur les prédictions hors-graphe (Brier et ECE
              suivis avant / après).
            - **Explicabilité** : SHAP `TreeExplainer` global et par zone climatique.
            - **Limite actuelle** : le pipeline tourne sur un jeu de données synthétique réaliste en attendant
              l'extraction complète des rasters réels. Les métriques ne sont pas encore issues de données terrain.
            - **Prochaine étape** : brancher le téléchargement réel (`python floodguard.py --download`) et valider
              le canal SMS avec des contacts locaux par zone.
            """
        )
