"""Console SOC Sentinel-XDR AI (S8)."""

from __future__ import annotations

import html as html_lib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import decisions
from src.audit import audit_log_path, log_event, read_events
from src.inference import (
    ARTIFACT_DIR,
    DEFAULT_MAX_EXPLANATIONS,
    DEFAULT_MAX_ROWS,
    SentinelXDR,
    artifacts_exist,
)

REPORT_DIR = PROJECT_ROOT / "reports"
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_flows.parquet"
SEVERITY_ORDER = ["Critique", "Élevée", "Moyenne", "Faible", "Info"]
SEVERITY_CLASS = {
    "Critique": "critique",
    "Élevée": "elevee",
    "Moyenne": "moyenne",
    "Faible": "faible",
    "Info": "info",
}
SEVERITY_RANK = {
    name: index for index, name in enumerate(reversed(SEVERITY_ORDER))
}
TARGET_LABELS = {
    "label": "Binaire (label)",
    "attack_cat": "Catégorie (attack_cat)",
    "label (anomaly)": "Anomalie (label)",
}


@st.cache_resource(show_spinner=False)
def get_engine(artifact_dir: str = str(ARTIFACT_DIR)) -> SentinelXDR:
    return SentinelXDR(Path(artifact_dir))


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def _format_rate(value) -> str:
    return f"{value:.1%}" if value is not None else "n/a"


def _format_ms(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


def _severity_badge(severity: str) -> str:
    css = SEVERITY_CLASS.get(severity, "info")
    label = html_lib.escape(str(severity))
    return f'<span class="xdr-sev xdr-sev-{css}">{label}</span>'


def _kpi_card(label: str, value: str, note: str, tone: str) -> str:
    return (
        f'<div class="xdr-kpi xdr-kpi-{tone}">'
        f'<div class="xdr-kpi-label">{html_lib.escape(label)}</div>'
        f'<div class="xdr-kpi-value">{html_lib.escape(value)}</div>'
        f'<div class="xdr-kpi-note">{html_lib.escape(note)}</div>'
        "</div>"
    )


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1480px;}
        .xdr-hero {
            border: 1px solid rgba(14, 165, 233, .28);
            background: linear-gradient(135deg, rgba(14, 165, 233, .10), rgba(99, 102, 241, .06));
            border-radius: 20px;
            padding: 1.2rem 1.35rem 1.1rem 1.35rem;
            margin-bottom: 1.1rem;
        }
        .xdr-kicker {
            color: #0284c7;
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        .xdr-title {
            font-size: 2rem;
            font-weight: 750;
            line-height: 1.15;
            margin-top: .28rem;
        }
        .xdr-subtitle {
            color: rgba(100, 116, 139, .98);
            font-size: .92rem;
            margin-top: .35rem;
        }
        .xdr-badges {margin-top: .7rem; display: flex; gap: .4rem; flex-wrap: wrap;}
        .xdr-badge {
            border: 1px solid rgba(100, 116, 139, .30);
            border-radius: 999px;
            color: rgba(71, 85, 105, .98);
            font-size: .72rem;
            font-weight: 600;
            padding: .18rem .55rem;
        }
        .xdr-kpi {
            border: 1px solid rgba(100, 116, 139, .28);
            border-radius: 16px;
            background: rgba(148, 163, 184, .06);
            min-height: 120px;
            padding: .9rem 1rem .85rem 1rem;
            margin-bottom: .7rem;
        }
        .xdr-kpi-label {
            color: rgba(100, 116, 139, .98);
            font-size: .7rem;
            font-weight: 700;
            letter-spacing: .08em;
            text-transform: uppercase;
        }
        .xdr-kpi-value {
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.2;
            margin-top: .25rem;
        }
        .xdr-kpi-note {
            color: rgba(100, 116, 139, .98);
            font-size: .77rem;
            margin-top: .3rem;
        }
        .xdr-kpi-critical {border-left: 4px solid #ef4444;}
        .xdr-kpi-warning {border-left: 4px solid #f59e0b;}
        .xdr-kpi-info {border-left: 4px solid #0ea5e9;}
        .xdr-kpi-ok {border-left: 4px solid #10b981;}
        .xdr-chips {display: flex; gap: .35rem; flex-wrap: wrap; margin: .2rem 0 .4rem 0;}
        .xdr-sev {
            border-radius: 999px;
            display: inline-block;
            font-size: .72rem;
            font-weight: 650;
            padding: .2rem .58rem;
        }
        .xdr-sev-critique {background: rgba(239, 68, 68, .14); color: #dc2626;}
        .xdr-sev-elevee {background: rgba(245, 158, 11, .16); color: #b45309;}
        .xdr-sev-moyenne {background: rgba(14, 165, 233, .14); color: #0369a1;}
        .xdr-sev-faible {background: rgba(16, 185, 129, .14); color: #047857;}
        .xdr-sev-info {background: rgba(100, 116, 139, .14); color: #475569;}
        .xdr-section {
            color: rgba(100, 116, 139, .98);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .10em;
            text-transform: uppercase;
            margin-top: 1.1rem;
        }
        .xdr-local-title {font-size: 1.2rem; font-weight: 700; margin: .25rem 0 .15rem 0;}
        .xdr-muted {color: rgba(100, 116, 139, .98); font-size: .82rem;}
        .xdr-empty {
            border: 1px dashed rgba(100, 116, 139, .38);
            border-radius: 16px;
            padding: 1.1rem 1.2rem;
            background: rgba(148, 163, 184, .04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(info: dict) -> None:
    thresholds = info["thresholds"]
    st.markdown(
        f"""
        <div class="xdr-hero">
            <div class="xdr-kicker">Sentinel-XDR · Security Operations</div>
            <div class="xdr-title">Détection et explication d'alertes réseau</div>
            <div class="xdr-subtitle">
                UNSW-NB15 · XGBoost calibré · IsolationForest · SHAP
            </div>
            <div class="xdr-badges">
                <span class="xdr-badge">Modèle {html_lib.escape(info['model_version'])}</span>
                <span class="xdr-badge">Seuil binaire {thresholds['binary_attack']:.4f}</span>
                <span class="xdr-badge">Seuil anomalie {thresholds['anomaly_score']:.4f}</span>
                <span class="xdr-badge">Budget FPR {thresholds['fpr_budget']:.0%}</span>
                <span class="xdr-badge">{info['n_features']} features encodées</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="xdr-empty">
            <div class="xdr-local-title">Prêt pour une analyse</div>
            <div class="xdr-muted">
                Choisissez l'échantillon d'exemple ou chargez un CSV /
                Parquet dans la barre latérale, puis lancez le scoring.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Échantillon d'exemple")
        st.caption(
            "300 flux UNSW-NB15 non vus à l'entraînement, équilibrés sur "
            "les 10 classes, avec étiquettes pour la vue erreurs."
        )
    with right:
        st.markdown("#### Vos flux")
        st.caption(
            "CSV ou Parquet avec les 34 colonnes brutes. Le scoring ne "
            "nécessite pas label/attack_cat; les étiquettes activent "
            "l'évaluation des erreurs."
        )


def render_kpis(result: dict, elapsed_seconds: float, explain: bool) -> None:
    summary = result["summary"]
    n_flows = summary["n_flows"]
    flows_per_second = n_flows / elapsed_seconds if elapsed_seconds > 0 else None
    inference_note = (
        f"{flows_per_second:,.0f} flux/s · SHAP inclus"
        if explain and flows_per_second is not None
        else (
            f"{flows_per_second:,.0f} flux/s"
            if flows_per_second is not None
            else "durée non disponible"
        )
    )

    columns = st.columns(4)
    cards = [
        _kpi_card(
            "Flux analysés",
            f"{n_flows:,}",
            "flux réseau lus dans le fichier",
            "info",
        ),
        _kpi_card(
            "Attaques détectées",
            f"{summary['n_attacks']:,}",
            f"taux d'attaque {summary['attack_rate']:.1%}",
            "critical",
        ),
        _kpi_card(
            "Anomalies Isolation Forest",
            f"{summary['n_anomalies']:,}",
            f"dont {summary['n_anomaly_only']:,} sans attaque binaire",
            "warning",
        ),
        _kpi_card(
            "Temps d'inférence",
            _format_ms(elapsed_seconds),
            inference_note,
            "ok",
        ),
    ]
    for column, card in zip(columns, cards):
        with column:
            st.markdown(card, unsafe_allow_html=True)

    severity_counts = summary["severity_counts"]
    chips = []
    for name in SEVERITY_ORDER:
        count = int(severity_counts.get(name, 0))
        css = SEVERITY_CLASS[name]
        chips.append(
            f'<span class="xdr-sev xdr-sev-{css}">{html_lib.escape(name)} · '
            f"{count:,}</span>"
        )
    alert_caption = (
        f"{summary['n_alerts']:,} alertes XDR · "
        f"taux d'alerte {summary['alert_rate']:.1%} · "
        f"seuil binaire {result['thresholds']['binary_attack']:.4f}"
    )
    st.markdown(
        f'<div class="xdr-chips">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(alert_caption)


def _alerts_frame(result: dict) -> pd.DataFrame:
    alerts = result.get("alerts", [])
    if not alerts:
        return pd.DataFrame()
    return pd.DataFrame(alerts)


def render_alerts(engine: SentinelXDR, frame: pd.DataFrame, result: dict) -> None:
    st.markdown(
        '<div class="xdr-section">File d\'alertes</div>',
        unsafe_allow_html=True,
    )
    alerts = _alerts_frame(result)
    if alerts.empty:
        st.info("Aucune alerte dans le fichier analysé.")
        return

    st.caption(
        f"{result['returned_alerts']:,} alertes affichées sur "
        f"{result['total_alerts']:,}. Les filtres portent sur les alertes "
        "retournées."
    )

    left, middle = st.columns(2)
    present_severities = [
        name for name in SEVERITY_ORDER if name in set(alerts["severity"])
    ]
    with left:
        selected_severities = st.multiselect(
            "Sévérité",
            present_severities,
            default=present_severities,
        )
    categories = sorted(
        alerts["attack_category"].dropna().astype(str).unique().tolist()
    )
    with middle:
        selected_categories = st.multiselect(
            "Catégorie",
            categories,
            default=categories,
        )

    filtered = alerts[
        alerts["severity"].isin(selected_severities)
        & alerts["attack_category"].isin(selected_categories)
    ].copy()
    if filtered.empty:
        st.warning("Aucune alerte ne correspond aux filtres.")
        return

    filtered["_rank"] = filtered["severity"].map(SEVERITY_RANK)
    filtered = filtered.sort_values(
        ["_rank", "attack_probability", "anomaly_score"],
        ascending=False,
    ).drop(columns="_rank")

    display = filtered[
        [
            "alert_id",
            "severity",
            "predicted_class",
            "attack_category",
            "attack_probability",
            "category_probability",
            "anomaly_score",
            "anomaly_flag",
        ]
    ].rename(
        columns={
            "alert_id": "Alerte",
            "severity": "Sévérité",
            "predicted_class": "Classe",
            "attack_category": "Catégorie",
            "attack_probability": "P(attaque)",
            "category_probability": "P(catégorie)",
            "anomaly_score": "Score anomalie",
            "anomaly_flag": "Anomalie",
        }
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "P(attaque)": st.column_config.ProgressColumn(
                "P(attaque)",
                min_value=0.0,
                max_value=1.0,
                format="percent",
            ),
            "P(catégorie)": st.column_config.ProgressColumn(
                "P(catégorie)",
                min_value=0.0,
                max_value=1.0,
                format="percent",
            ),
            "Score anomalie": st.column_config.NumberColumn(
                "Score anomalie",
                format="%.3f",
            ),
            "Anomalie": st.column_config.CheckboxColumn("Anomalie"),
        },
    )

    labels = {
        row.alert_id: (
            f"{row.alert_id} · {row.severity} · {row.attack_category} · "
            f"P(attaque)={row.attack_probability:.1%}"
        )
        for row in filtered.itertuples()
    }
    selected_alert_id = st.selectbox(
        "Alerte à inspecter",
        filtered["alert_id"].tolist(),
        format_func=lambda alert_id: labels[alert_id],
    )
    st.caption(
        "Sélectionnez une alerte pour afficher son explication SHAP "
        "détaillée."
    )

    download_frame = filtered.drop(columns=["top_factors"], errors="ignore")
    st.download_button(
        "Télécharger les alertes filtrées (CSV)",
        download_frame.to_csv(index=False).encode("utf-8"),
        file_name="sentinel_xdr_alertes.csv",
        mime="text/csv",
        width="stretch",
    )

    selected = filtered.loc[
        filtered["alert_id"] == selected_alert_id
    ].iloc[0]
    render_explanation(
        engine,
        frame,
        int(selected["row_index"]),
        str(selected["alert_id"]),
        result["analysis_id"],
    )


def _factor_table(factors: list[dict]) -> pd.DataFrame:
    if not factors:
        return pd.DataFrame()
    table = pd.DataFrame(factors)
    table = table.rename(
        columns={
            "feature": "Feature encodée",
            "contribution": "Contribution SHAP",
            "direction": "Effet",
            "feature_value": "Valeur transformée",
        }
    )
    return table


def _render_factor_chart(factors: list[dict], title: str) -> None:
    table = _factor_table(factors)
    if table.empty:
        st.info("Aucun facteur SHAP disponible pour ce flux.")
        return
    st.markdown(f"##### {title}")
    chart_data = table.set_index("Feature encodée")["Contribution SHAP"]
    st.bar_chart(chart_data, horizontal=True, height=310)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Contribution SHAP": st.column_config.NumberColumn(
                "Contribution SHAP",
                format="%.4f",
            ),
            "Valeur transformée": st.column_config.NumberColumn(
                "Valeur transformée",
                format="%.4f",
            ),
        },
    )


def render_explanation(
    engine: SentinelXDR,
    frame: pd.DataFrame,
    row_index: int,
    alert_id: str,
    analysis_id: str,
) -> None:
    with st.spinner("Calcul des contributions SHAP..."):
        explanation = engine.explain_flow(frame, row_index)

    st.markdown(
        '<div class="xdr-section">Explication locale du flux</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="xdr-local-title">{html_lib.escape(alert_id)} '
        f'{_severity_badge(explanation["severity"])}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Contributions SHAP calculées sur le XGBoost brut; probabilités "
        "calibrées. Un signe positif pousse vers l'attaque."
    )

    decision = pd.DataFrame(
        {
            "Signal": [
                "Classe binaire",
                "Catégorie prédite",
                "Probabilité d'attaque",
                "Probabilité de catégorie",
                "Score anomalie",
                "Anomalie détectée",
                "Sévérité",
            ],
            "Valeur": [
                explanation["predicted_class"],
                explanation["attack_category"],
                _format_rate(explanation["attack_probability"]),
                _format_rate(explanation["category_probability"]),
                f"{explanation['anomaly_score']:.4f}",
                "Oui" if explanation["anomaly_flag"] else "Non",
                explanation["severity"],
            ],
        }
    )

    left, right = st.columns([0.36, 0.64])
    with left:
        st.dataframe(decision, hide_index=True, width="stretch")
        with st.expander("Flux réseau analysé"):
            flow = pd.DataFrame(
                [
                    {"feature": key, "value": str(value)}
                    for key, value in explanation["flow"].items()
                ]
            )
            st.dataframe(flow, hide_index=True, width="stretch")
        st.caption(
            "Les décisions analyste sont tracées dans logs/audit.jsonl."
        )
        confirm_column, false_positive_column = st.columns(2)
        with confirm_column:
            confirm = st.button(
                "Confirmer l'alerte",
                key=f"confirm-{alert_id}",
                width="stretch",
            )
        with false_positive_column:
            false_positive = st.button(
                "Marquer faux positif",
                key=f"false-positive-{alert_id}",
                width="stretch",
            )
        if confirm or false_positive:
            decision_label = "confirmee" if confirm else "faux_positif"
            log_event(
                "analyst_decision",
                analysis_id=analysis_id,
                alert_id=alert_id,
                row_index=int(row_index),
                decision=decision_label,
                predicted_class=explanation["predicted_class"],
                attack_category=explanation["attack_category"],
                severity=explanation["severity"],
                attack_probability=explanation["attack_probability"],
            )
            st.success(
                "Décision enregistrée dans le journal d'audit : "
                f"{decision_label}."
            )
    with right:
        _render_factor_chart(
            explanation.get("binary_top_factors", []),
            "Détection binaire : facteurs SHAP",
        )
        if explanation["category_probability"] is None:
            st.info("Seul Isolation Forest a déclenché cette alerte. SHAP explique "
                    "le score binaire de XGBoost, pas la décision d’Isolation Forest.")
            return
        _render_factor_chart(
            explanation.get("category_top_factors", []),
            f"Typage « {explanation['attack_category']} » : facteurs SHAP",
        )
        st.caption(explanation["explanation_note"])


def render_errors(result: dict) -> None:
    st.markdown(
        '<div class="xdr-section">Erreurs supervisées</div>',
        unsafe_allow_html=True,
    )
    evaluation = result.get("evaluation")
    if not evaluation:
        st.info(
            "Le fichier ne contient pas de colonne label ou attack_cat. "
            "Le scoring reste disponible; les étiquettes activent cette vue."
        )
        return

    binary = evaluation["binary_metrics"]
    st.markdown("#### Synthèse binaire")
    summary = pd.DataFrame(
        [
            {
                "Exactitude": binary["accuracy"],
                "Macro-F1": binary["macro_f1"],
                "Rappel attaque": binary.get("recall_attack"),
                "FPR attaque": binary.get("fpr_attack"),
            }
        ]
    )
    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Exactitude": st.column_config.NumberColumn(
                format="percent"
            ),
            "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Rappel attaque": st.column_config.NumberColumn(
                format="percent"
            ),
            "FPR attaque": st.column_config.NumberColumn(format="percent"),
        },
    )

    confusion = binary["confusion_matrix"]
    left, right = st.columns([0.36, 0.64])
    with left:
        st.markdown("#### Matrice de confusion")
        st.dataframe(
            pd.DataFrame(
                confusion["matrix"],
                index=confusion["labels"],
                columns=confusion["labels"],
            ),
            width="stretch",
        )
    with right:
        per_class = pd.DataFrame.from_dict(
            binary["per_class"],
            orient="index",
        ).reset_index()
        per_class = per_class.rename(
            columns={
                "index": "Classe",
                "support": "Support",
                "precision": "Précision",
                "recall": "Rappel",
                "f1": "F1",
                "fpr": "FPR",
                "pr_auc_ovr": "PR-AUC",
            }
        )
        st.markdown("#### Métriques par classe")
        st.dataframe(
            per_class[
                [
                    "Classe",
                    "Support",
                    "Précision",
                    "Rappel",
                    "F1",
                    "FPR",
                    "PR-AUC",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Précision": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "Rappel": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "FPR": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "F1": st.column_config.NumberColumn(format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    typing = evaluation.get("typing_metrics")
    if not typing:
        return

    st.divider()
    st.markdown("#### Erreurs de typage des attaques")
    st.caption(
        f"{typing['n_true_attacks']:,} attaques réelles · "
        f"{typing['n_detected_by_binary']:,} détectées par le binaire · "
        f"typage correct sur détectées "
        f"{_format_rate(typing['typing_accuracy_on_detected'])} · "
        f"bout-en-bout {_format_rate(typing['end_to_end_typing_accuracy'])}"
    )

    typing_table = pd.DataFrame(evaluation["per_class_typing"])
    if typing_table.empty:
        st.info("Pas d'attaque dans ce fichier.")
        return

    typing_table = typing_table.rename(
        columns={
            "attack_category": "Catégorie",
            "support": "Support",
            "detected": "Détectées",
            "missed_by_binary": "Manquées binaire",
            "typing_correct": "Typage correct",
            "typing_wrong": "Typage faux",
            "detection_rate": "Taux détection",
            "typing_accuracy_on_detected": "Précision typage",
            "end_to_end_accuracy": "Bout-en-bout",
            "top_wrong_prediction": "Confusion fréquente",
        }
    )
    typing_table["Erreurs"] = (
        typing_table["Manquées binaire"] + typing_table["Typage faux"]
    )
    typing_table = typing_table.sort_values(
        "Erreurs",
        ascending=False,
    )

    left, right = st.columns([0.58, 0.42])
    with left:
        st.dataframe(
            typing_table[
                [
                    "Catégorie",
                    "Support",
                    "Détectées",
                    "Manquées binaire",
                    "Typage faux",
                    "Erreurs",
                    "Taux détection",
                    "Précision typage",
                    "Confusion fréquente",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Taux détection": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "Précision typage": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
            },
        )
    with right:
        st.markdown("#### Répartition des erreurs")
        error_chart = typing_table.set_index("Catégorie")[
            ["Manquées binaire", "Typage faux"]
        ]
        st.bar_chart(error_chart, horizontal=True, height=360)

    top_confusions = pd.DataFrame(evaluation.get("top_confusions", []))
    if not top_confusions.empty:
        st.markdown("#### Principales confusions de typage")
        st.dataframe(
            top_confusions.rename(
                columns={
                    "true_category": "Vraie catégorie",
                    "predicted_category": "Catégorie prédite",
                    "count": "Nombre",
                }
            ),
            hide_index=True,
            width="stretch",
        )


def build_comparison_frame() -> pd.DataFrame:
    rows = []
    comparison = load_json(str(REPORT_DIR / "s5_comparison.json"))
    if comparison:
        for row in comparison.get("rows", []):
            rows.append(
                {
                    "target": row.get("target"),
                    "model": row.get("model"),
                    "source": row.get("source"),
                    "split": row.get("split"),
                    "macro_f1": row.get("macro_f1"),
                    "recall": row.get("recall"),
                    "recall_metric": row.get("recall_metric"),
                    "fpr": row.get("fpr"),
                    "pr_auc": row.get("pr_auc"),
                    "model_only_ms_per_1000": row.get(
                        "model_only_ms_per_1000"
                    ),
                    "end_to_end_ms_per_1000": row.get(
                        "end_to_end_ms_per_1000"
                    ),
                }
            )

    s6 = load_json(str(REPORT_DIR / "s6_calibration_explain.json"))
    if s6:
        for target, data in s6.get("targets", {}).items():
            test = data.get("test_evaluation", {})
            if target == "label":
                test_recall = test.get("per_class", {}).get(
                    "Attack", {}
                ).get("recall")
                test_fpr = test.get("fpr_attack")
                test_pr_auc = test.get("pr_auc_attack")
                val = data.get("val_metrics_at_selected_threshold", {})
                val_recall = val.get("per_class", {}).get(
                    "Attack", {}
                ).get("recall")
                val_fpr = val.get("fpr_attack")
                val_pr_auc = val.get("pr_auc_attack")
                recall_metric = "attack"
            else:
                test_recall = test.get("macro_recall")
                test_fpr = test.get("macro_fpr")
                test_pr_auc = test.get("macro_pr_auc")
                val = data.get("val_metrics_calibrated", {})
                val_recall = val.get("macro_recall")
                val_fpr = val.get("macro_fpr")
                val_pr_auc = val.get("macro_pr_auc")
                recall_metric = "macro"

            for split, metrics, recall, fpr, pr_auc in (
                (
                    "val",
                    val,
                    val_recall,
                    val_fpr,
                    val_pr_auc,
                ),
                (
                    "test",
                    test,
                    test_recall,
                    test_fpr,
                    test_pr_auc,
                ),
            ):
                rows.append(
                    {
                        "target": target,
                        "model": "XGBoost calibré",
                        "source": "S6",
                        "split": split,
                        "macro_f1": metrics.get("macro_f1"),
                        "recall": recall,
                        "recall_metric": recall_metric,
                        "fpr": fpr,
                        "pr_auc": pr_auc,
                        "model_only_ms_per_1000": None,
                        "end_to_end_ms_per_1000": None,
                    }
                )
    return pd.DataFrame(rows)


def render_fpr_and_latency() -> None:
    report = load_json(str(REPORT_DIR / "s8_tests_latency_fpr.json"))
    if not report:
        st.caption(
            "Rapport S8 absent : relancez python -m src.s8_benchmark."
        )
        return

    fpr = report.get("fpr", {})
    binary = fpr.get("binary")
    anomaly = fpr.get("anomaly")
    if binary:
        st.markdown("#### Bilan FPR : validation → test")
        st.caption(
            "Seuil figé sur val, aucun réajustement après observation du "
            "test. Le budget FPR porte sur la classe attaque."
        )
        rows = [
            {
                "Détecteur": "XGBoost calibré",
                "Seuil": binary["threshold"],
                "Rappel val": binary["val"]["recall_attack"],
                "Rappel test": binary["test"]["recall_attack"],
                "FPR val": binary["val"]["fpr"],
                "FPR test": binary["test"]["fpr"],
                "Écart FPR": binary["delta_test_minus_val"],
                "Budget": binary["fpr_budget"],
            }
        ]
        if anomaly:
            rows.append(
                {
                    "Détecteur": "Isolation Forest",
                    "Seuil": anomaly["threshold"],
                    "Rappel val": anomaly["val"]["recall_attack"],
                    "Rappel test": anomaly["test"]["recall_attack"],
                    "FPR val": anomaly["val"]["fpr"],
                    "FPR test": anomaly["test"]["fpr"],
                    "Écart FPR": anomaly["delta_test_minus_val"],
                    "Budget": None,
                }
            )
        fpr_table = pd.DataFrame(rows)
        st.dataframe(
            fpr_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Seuil": st.column_config.NumberColumn(format="%.4f"),
                "Rappel val": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "Rappel test": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "FPR val": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "FPR test": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="percent",
                ),
                "Écart FPR": st.column_config.NumberColumn(format="%.4f"),
                "Budget": st.column_config.NumberColumn(format="percent"),
            },
        )
        if not binary["budget_respected_on_test"]:
            st.warning(
                "Le budget FPR de 10 % est respecté sur validation "
                f"({binary['val']['fpr']:.1%}) mais dépassé sur test "
                f"({binary['test']['fpr']:.1%}). C'est un décalage de "
                "distribution UNSW-NB15 documenté, pas une fuite de données. "
                "Le seuil n'est pas réajusté après le test."
            )

    latency = report.get("latency", {}).get("rows", [])
    if latency:
        st.markdown("#### Latence du pipeline (S8)")
        st.caption(
            "Médiane sur lots du split test, prétraitement + scoring "
            "binaire/multi-classe + IsolationForest. SHAP binaire mesuré "
            "séparément."
        )
        latency_table = pd.DataFrame(
            [
                {
                    "Lot": row["batch_size"],
                    "Prétraitement (ms)": row["preprocessing"][
                        "median_ms"
                    ],
                    "Scoring (ms)": row["scoring"]["median_ms"],
                    "SHAP binaire (ms)": row["shap_binary"]["median_ms"],
                    "Bout-en-bout (ms)": row["end_to_end"]["median_ms"],
                    "Débit bout-en-bout (flux/s)": row["end_to_end"][
                        "flows_per_second"
                    ],
                }
                for row in latency
            ]
        )
        st.dataframe(
            latency_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Prétraitement (ms)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Scoring (ms)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "SHAP binaire (ms)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Bout-en-bout (ms)": st.column_config.NumberColumn(
                    format="%.2f"
                ),
                "Débit bout-en-bout (flux/s)": st.column_config.NumberColumn(
                    format="%.0f"
                ),
            },
        )
        fastest = max(
            latency,
            key=lambda row: row["end_to_end"]["flows_per_second"] or 0,
        )
        st.caption(
            "Meilleur débit mesuré : "
            f"{fastest['end_to_end']['flows_per_second']:,.0f} flux/s "
            f"pour des lots de {fastest['batch_size']:,} flux."
        )


def render_comparison() -> None:
    st.markdown(
        '<div class="xdr-section">Comparaison des modèles · S3 → S6</div>',
        unsafe_allow_html=True,
    )
    comparison = build_comparison_frame()
    if comparison.empty:
        st.warning("Comparaison indisponible : rapports S5/S6 absents.")
        return

    split = st.radio(
        "Split évalué",
        ["test", "val"],
        horizontal=True,
        index=0,
    )
    table = comparison[comparison["split"] == split].copy()
    table["Cible"] = table["target"].map(TARGET_LABELS).fillna(
        table["target"]
    )
    table = table.sort_values(
        ["target", "macro_f1"],
        ascending=[True, False],
    )
    table = table.rename(
        columns={
            "model": "Modèle",
            "source": "Source",
            "macro_f1": "Macro-F1",
            "recall": "Rappel",
            "fpr": "FPR",
            "pr_auc": "PR-AUC",
            "end_to_end_ms_per_1000": "Latence e2e (ms/1k)",
        }
    )
    st.dataframe(
        table[
            [
                "Cible",
                "Modèle",
                "Source",
                "Macro-F1",
                "Rappel",
                "FPR",
                "PR-AUC",
                "Latence e2e (ms/1k)",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Rappel": st.column_config.NumberColumn(format="%.4f"),
            "FPR": st.column_config.NumberColumn(format="%.4f"),
            "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Latence e2e (ms/1k)": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )
    st.caption(
        "Rappel = classe Attack pour la cible binaire; moyenne macro pour "
        "attack_cat. La latence S6 n'est pas isolée dans le rapport S5; "
        "le tableau S8 ci-dessous mesure le pipeline complet."
    )

    if not table.empty:
        pivot = table.pivot_table(
            index="Modèle",
            columns="Cible",
            values="Macro-F1",
            aggfunc="max",
        )
        st.markdown("#### Macro-F1 par modèle")
        st.bar_chart(pivot, height=360)

    st.divider()
    render_fpr_and_latency()


def render_decisions() -> None:
    st.subheader("Décisions par flux")
    st.caption("50 dernières analyses locales. Les lignes commencent à zéro.")
    history = decisions.recent()
    st.dataframe(history, hide_index=True, width="stretch")
    if not history.empty:
        selected = st.selectbox("Identifiant de l’analyse", history["id"].tolist())
        records = decisions.details(selected)
        st.dataframe(records, hide_index=True, width="stretch")
        st.download_button("Exporter les décisions", records.to_csv(index=False),
                           f"decisions_{selected}.csv", "text/csv")


def render_audit() -> None:
    render_decisions()
    st.markdown(
        '<div class="xdr-section">Journal d\'audit</div>',
        unsafe_allow_html=True,
    )
    path = audit_log_path()
    st.caption(
        f"Fichier : {path} · analyses, prédictions API et décisions "
        "analyste horodatées en UTC."
    )
    events = read_events(limit=200)
    if not events:
        st.info("Aucun événement enregistré pour l'instant.")
        return

    frame = pd.DataFrame(events)
    preferred = [
        "timestamp",
        "event",
        "analysis_id",
        "source",
        "filename",
        "input_rows",
        "total_alerts",
        "n_attacks",
        "n_anomalies",
        "labels_available",
        "alert_id",
        "decision",
        "attack_category",
        "severity",
        "attack_probability",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "elapsed_seconds",
        "detail",
    ]
    ordered = [column for column in preferred if column in frame.columns]
    ordered += [column for column in frame.columns if column not in ordered]
    st.dataframe(frame[ordered], hide_index=True, width="stretch")
    st.download_button(
        "Télécharger le journal (JSONL)",
        data=path.read_bytes(),
        file_name="sentinel_xdr_audit.jsonl",
        mime="application/x-ndjson",
        width="stretch",
    )


def _render_sidebar(engine: SentinelXDR) -> tuple[bool, object, int, int, str]:
    info = engine.model_info()
    with st.sidebar:
        st.markdown("### Sentinel-XDR")
        st.caption("Console SOC de détection et d'explication.")
        st.divider()
        source = st.radio(
            "Source de flux",
            ["Échantillon d'exemple", "Fichier"],
            horizontal=True,
        )
        uploaded = None
        if source == "Échantillon d'exemple":
            st.caption(
                "300 flux non vus à l'entraînement · 30 par classe · "
                "seed 42."
            )
            analyze = st.button(
                "Analyser l'échantillon d'exemple",
                type="primary",
                width="stretch",
                disabled=not SAMPLE_PATH.exists(),
                key="analyze_sample",
            )
            if not SAMPLE_PATH.exists():
                st.caption("Échantillon absent : data/sample_flows.parquet.")
        else:
            uploaded = st.file_uploader(
                "Fichier de flux (CSV ou Parquet)",
                type=["csv", "parquet"],
            )
            analyze = st.button(
                "Analyser le fichier",
                type="primary",
                width="stretch",
                disabled=uploaded is None,
                key="analyze_upload",
            )

        with st.expander("Paramètres d'analyse", expanded=False):
            max_rows = st.slider(
                "Alertes retournées",
                min_value=100,
                max_value=5000,
                value=min(DEFAULT_MAX_ROWS, 5000),
                step=100,
            )
            max_explanations = st.slider(
                "Explications SHAP en lot",
                min_value=0,
                max_value=100,
                value=min(DEFAULT_MAX_EXPLANATIONS, 100),
                step=5,
            )
        st.divider()
        st.caption(f"Modèle {info['model_version']} · {info['n_features']} features")
        st.caption(
            "Seuil attaque "
            f"{info['thresholds']['binary_attack']:.4f} · seuil anomalie "
            f"{info['thresholds']['anomaly_score']:.4f}"
        )
        st.caption(
            "Prétraitement fit sur train · seuils figés · FPR suivi sur val"
        )
    return analyze, uploaded, max_rows, max_explanations, source


def _analyze(
    engine: SentinelXDR,
    source: str,
    uploaded,
    max_rows: int,
    max_explanations: int,
) -> None:
    if source == "Échantillon d'exemple":
        if not SAMPLE_PATH.exists():
            st.error("Échantillon absent.")
            return
        data = SAMPLE_PATH.read_bytes()
        filename = SAMPLE_PATH.name
        signature = (filename, len(data))
    else:
        if uploaded is None:
            return
        data = uploaded.getvalue()
        filename = uploaded.name
        signature = (filename, uploaded.size)

    try:
        with st.spinner("Lecture du fichier..."):
            frame = engine.read_dataframe(data, filename)
        start = time.perf_counter()
        with st.spinner("Scoring, alertes et explications..."):
            result = engine.predict_dataframe(
                frame,
                max_rows=max_rows,
                explain=max_explanations > 0,
                max_explanations=max_explanations,
                audit_input=("Streamlit", data),
            )
        elapsed = time.perf_counter() - start
        st.session_state["analysis"] = {
            "frame": frame,
            "result": result,
            "filename": filename,
            "signature": signature,
            "elapsed_seconds": elapsed,
            "explain": max_explanations > 0,
        }
        log_event(
            "ui_analysis",
            analysis_id=result["analysis_id"],
            source=source,
            filename=filename,
            input_rows=result["input_rows"],
            total_alerts=result["total_alerts"],
            n_attacks=result["summary"]["n_attacks"],
            n_anomalies=result["summary"]["n_anomalies"],
            labels_available=result["labels_available"],
            elapsed_seconds=round(elapsed, 4),
            model_version=result["model_version"],
            explain=max_explanations > 0,
        )
    except Exception as error:
        st.error(f"Analyse impossible : {error}")


def main() -> None:
    st.set_page_config(
        page_title="Sentinel-XDR AI · SOC",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_style()

    if not artifacts_exist(ARTIFACT_DIR):
        st.error(
            "Artefacts d'inférence absents. Construisez-les avant de lancer "
            "le dashboard."
        )
        st.code("python -m src.inference build", language="bash")
        st.stop()

    engine = get_engine()
    info = engine.model_info()
    render_header(info)

    analyze, uploaded, max_rows, max_explanations, source = _render_sidebar(
        engine
    )
    if analyze:
        _analyze(
            engine,
            source,
            uploaded,
            max_rows,
            max_explanations,
        )

    analysis = st.session_state.get("analysis")
    if analysis is None:
        render_empty_state()
        with st.expander("Journal d’audit"):
            render_audit()
        return

    if source == "Échantillon d'exemple" and SAMPLE_PATH.exists():
        expected_signature = (
            SAMPLE_PATH.name,
            SAMPLE_PATH.stat().st_size,
        )
    elif source == "Fichier" and uploaded is not None:
        expected_signature = (uploaded.name, uploaded.size)
    else:
        expected_signature = None

    if (
        expected_signature is not None
        and expected_signature != analysis["signature"]
    ):
        st.warning(
            "L'analyse affichée provient de "
            f"« {analysis['filename']} ». Lancez l'analyse de la source "
            "sélectionnée pour l'actualiser."
        )

    frame = analysis["frame"]
    result = analysis["result"]
    st.markdown(
        f'<div class="xdr-section">Analyse · {html_lib.escape(analysis["filename"])}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"{result['input_rows']:,} flux lus · "
        f"{result['total_alerts']:,} alertes XDR · "
        f"modèle {result['model_version']}"
    )
    render_kpis(result, analysis["elapsed_seconds"], analysis["explain"])
    st.divider()

    st.caption(f"Identifiant de l’analyse {result['analysis_id']}")
    if result["evaluation"]:
        metrics = result["evaluation"]["alert_metrics"]
        st.info(
            f"Alertes combinées (binaire ou anomalie) · {metrics['fp']} faux positifs · "
            f"FPR {_format_rate(metrics['fpr_attack'])} · "
            f"Rappel {_format_rate(metrics['recall_attack'])} · "
            f"Précision {_format_rate(metrics['precision'])}"
        )
    alerts_tab, errors_tab, comparison_tab, audit_tab = st.tabs(
        [
            "Alertes & Explication SHAP",
            "Erreurs par Classe",
            "Comparaison des Modèles S3–S6",
            "Journal d'audit",
        ]
    )
    with alerts_tab:
        render_alerts(engine, frame, result)
    with errors_tab:
        render_errors(result)
    with comparison_tab:
        render_comparison()
    with audit_tab:
        render_audit()


if __name__ == "__main__":
    main()
