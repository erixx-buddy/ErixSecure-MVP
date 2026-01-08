import  pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import numpy as np
from collections import defaultdict
from datetime import datetime, timezone
import json
from dataclasses import asdict
#import uuid
import math

def is_quantized_float(series: pd.Series, tol: float = 1e-6) -> bool:
    """
    Detect floats that behave like encoded integers (IDs stored as float).
    Example: 1.0, 2.0, 3.0, ...
    """
    series = series.dropna()
    if series.empty:
        return False

    fractional = (series % 1).abs()
    return (fractional < tol).mean() > 0.99


def auto_exclude_id_like_columns(
    df: pd.DataFrame,
    int_uniqueness_threshold: float = 0.98,
    float_uniqueness_threshold: float = 0.9999,
    min_rows: int = 1000
) -> list[str]:
    """
    Identify numeric columns that behave like identifiers.

    - Integers: aggressively filtered
    - Floats: only filtered if quantized (safe for sensors)
    """
    exclude_columns = []

    for col in df.columns:
        series = df[col]

        if not pd.api.types.is_numeric_dtype(series):
            continue

        series = series.dropna()
        if len(series) < min_rows:
            continue

        uniqueness_ratio = series.nunique() / len(series)

        if pd.api.types.is_integer_dtype(series):
            if uniqueness_ratio >= int_uniqueness_threshold:
                exclude_columns.append(col)

        elif pd.api.types.is_float_dtype(series):
            if (
                uniqueness_ratio >= float_uniqueness_threshold
                and is_quantized_float(series)
            ):
                exclude_columns.append(col)

    if exclude_columns:
        print(f"[Auto-ID Filter] Excluding columns: {exclude_columns}")

    return exclude_columns


def load_dataset(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv(path)
    print("Dataset loaded successfully")
    print(f"Original shape: {df.shape}")
    return df

def extract_numeric_features(
    df: pd.DataFrame,
    exclude_columns: list[str] | None = None
) -> pd.DataFrame:
    """
    Select numeric columns for ML processing,
    explicitly excluding ID / label columns.
    """
    if exclude_columns is None:
        exclude_columns = []

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=["number"])

    # Explicitly drop known ID / label columns
    numeric_df = numeric_df.drop(
        columns=[col for col in exclude_columns if col in numeric_df.columns],
        errors="ignore"
    )

    print("\nNumeric feature columns used for ML:")
    print(list(numeric_df.columns))

    print(f"Numeric shape (before cleaning): {numeric_df.shape}")
    return numeric_df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with missing values.
    """
    """
       Remove rows with NaN or infinite values.
       Required for real-world datasets like CIC-IDS.
       """
    # Replace infinities with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop all invalid rows
    cleaned_df = df.dropna()

    print(f"Numeric shape (after NaN/Inf removal): {cleaned_df.shape}")
   # cleaned_df = df.dropna()
   # print(f"Numeric shape (after NaN removal): {cleaned_df.shape}")
    return cleaned_df

def scale_features(df: pd.DataFrame):
    """
    Standardize numeric features.
    """
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df)

    print(f"Scaled data shape: {scaled_array.shape}")
    return scaled_array


def generate_anomaly_scores(scaled_data: np.ndarray) -> np.ndarray:
    """
    Train Isolation Forest and return continuous anomaly scores.
    No fixed contamination assumption.
    Higher score = more anomalous.
    """

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(scaled_data)

    # decision_function: higher = more normal
    raw_scores = model.decision_function(scaled_data)

    # convert to anomaly-oriented score (higher = more anomalous)
    anomaly_scores = -raw_scores

    print("\nAnomaly score generation completed")
    print("Score statistics:")
    print("Min:", anomaly_scores.min())
    print("Max:", anomaly_scores.max())
    print("Mean:", anomaly_scores.mean())

    return anomaly_scores

def detect_anomalies_iqr(
    anomaly_scores: np.ndarray,
    iqr_multiplier: float = 1.5,
    epsilon: float = 1e-6
) -> dict:
    """
    IQR-based anomaly detection with zero-variance protection.
    """

    scores = anomaly_scores.flatten()

    q1 = np.percentile(scores, 25)
    q3 = np.percentile(scores, 75)

    iqr = q3 - q1

    # Guard against flat distributions
    if iqr < epsilon:
        print("\n IQR near zero — data distribution is extremely clean.")
        print("No meaningful anomalies detected.")

        return {
            "threshold": None,
            "anomaly_indices": np.array([]),
            "anomaly_scores": np.array([]),
            "anomaly_ratio": 0.0,
            "note": "Distribution variance too low for anomaly detection"
        }

    threshold = q3 + iqr_multiplier * iqr

    anomaly_indices = np.where(scores > threshold)[0]
    detected_anomalies = scores[anomaly_indices]

    anomaly_ratio = len(anomaly_indices) / len(scores)

    print("\nIQR-based anomaly detection")
    print(f"Q1: {q1:.6f}")
    print(f"Q3: {q3:.6f}")
    print(f"IQR: {iqr:.6f}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Detected anomalies: {len(anomaly_indices)}")
    print(f"Anomaly ratio: {anomaly_ratio:.6%}")

    return {
        "threshold": threshold,
        "anomaly_indices": anomaly_indices,
        "anomaly_scores": detected_anomalies,
        "anomaly_ratio": anomaly_ratio,
    }

def compute_mad_baseline(
    numeric_df: pd.DataFrame,
    epsilon: float = 1e-6
) -> dict:
    """
    Compute robust baseline statistics ONCE using Median and MAD.

    - Resistant to outliers
    - Zero-division safe
    - Reusable across all anomaly explanations
    """

    medians = numeric_df.median()

    mad = (numeric_df - medians).abs().median()

    # Zero-division guard (CRITICAL)
    mad_safe = mad.apply(lambda x: max(x, epsilon))

    return {
        "median": medians,
        "mad": mad_safe


    }

# ================================
# Day-3 Step-1: FAST anomaly ranking
# ================================

def rank_anomalies_fast(
    anomaly_scores: np.ndarray,
    anomaly_indices: np.ndarray,
    top_k: int
) -> np.ndarray:
    """
    Rank anomalies using model anomaly scores only.

    FAST:
    - No explanations
    - No MAD
    - No DataFrame ops
    """

    scored = [
        (idx, anomaly_scores[idx])
        for idx in anomaly_indices
    ]

    scored_sorted = sorted(
        scored,
        key=lambda x: x[1],
        reverse=True
    )

    return np.array([idx for idx, _ in scored_sorted[:top_k]])


def explain_anomaly_mad(
    numeric_df: pd.DataFrame,
    anomaly_pos: int,
    baseline: dict,
    top_k: int = 5
) -> pd.DataFrame:
    """
    Explain one anomaly using robust MAD-based deviation.

    Fixes:
    - No recomputation of baseline (performance)
    - Includes actual & median values (context)
    - Uses positional indexing safely (after reset_index)
    """

    medians = baseline["median"]
    mad = baseline["mad"]

    # Positional access (SAFE after reset_index)
    row = numeric_df.iloc[anomaly_pos]

    # Robust deviation score
    deviation = (row - medians).abs() / mad

    explanation = (
        deviation
        .sort_values(ascending=False)
        .head(top_k)
        .reset_index()
    )

    explanation.columns = ["feature", "robust_deviation_score"]

    # Context (CRITICAL for humans)
    explanation["actual_value"] = row[explanation["feature"]].values
    explanation["baseline_median"] = medians[explanation["feature"]].values

    return explanation


def consolidate_features(
    explanation_df: pd.DataFrame,
    feature_groups: dict
) -> pd.DataFrame:
    """
    Consolidate low-level features into high-level behavioral categories
    with lightweight traceability.

    Strategy:
    - Group features by semantic meaning
    - Use MAX deviation per category (severity-focused)
    - Expose top contributing feature per category
    - Preserve uncategorized features (no black holes)

    Returns:
    - DataFrame with: category, aggregated_score, top_feature
    """

    records = []
    used_features = set()

    # Process defined feature groups
    for category, features in feature_groups.items():
        matched = explanation_df[
            explanation_df["feature"].isin(features)
        ]

        if matched.empty:
            continue

        # Track used features
        used_features.update(matched["feature"].tolist())

        # Identify top contributor
        top_row = matched.loc[
            matched["robust_deviation_score"].idxmax()
        ]

        records.append({
            "category": category,
            "aggregated_score": top_row["robust_deviation_score"],
            "top_feature": top_row["feature"]
        })

    # Catch-all bucket for unmatched features
    uncategorized = explanation_df[
        ~explanation_df["feature"].isin(used_features)
    ]

    if not uncategorized.empty:
        top_row = uncategorized.loc[
            uncategorized["robust_deviation_score"].idxmax()
        ]

        records.append({
            "category": "Uncategorized",
            "aggregated_score": top_row["robust_deviation_score"],
            "top_feature": top_row["feature"]
        })

    return (
        pd.DataFrame(records)
        .sort_values("aggregated_score", ascending=False)
        .reset_index(drop=True)
    )


# Day-3 Step-2: Feature Groups

FEATURE_GROUPS = {
    "Network_Volume": [
        "BytesSent",
        "BytesReceived",
        "PacketsSent",
        "PacketsReceived",
        "Duration",
    ],

    "Ports": [
        "SourcePort",
        "DestinationPort",
    ],

    "Identity": [
        "SourceIP",
        "DestinationIP",
        "UserID",
        "SessionID",
    ],

    "Protocol": [
        "Protocol",
    ],
    "Timing": [
        "Idle",
        "Idle Min",
        "Idle Max",
        "Idle Mean",
        "Active",
        "Active Min",
        "Active Max",
        "Active Mean",
    ],
}


# Day-3 Step-3: Natural-language summaries
# ----------------------------------

CATEGORY_TEMPLATES = {
    "Network_Volume": "Unusual network traffic volume detected",
    "Ports": "Abnormal port usage observed",
    "Identity": "Suspicious identity-related activity detected",
    "Protocol": "Unexpected protocol behavior identified",
    "Timing": "Irregular timing or duration patterns detected",
    "Uncategorized": "Unusual system behavior detected",
    "Idle": "Flow Timing",
    "Active": "Flow Timing",
    "Dur": "Flow Timing",
    "Bytes": "Traffic Volume",
    "Pkts": "Packet Behavior",
    "Pkt": "Packet Behavior",
    "Load": "Throughput",
    "Rate": "Traffic Rate"
}

def severity_phrase(score: float) -> str:
    if score >= 6:
        return "strongly suggests"
    elif score >= 4:
        return "suggests"
    else:
        return "may indicate"

def generate_anomaly_summary(consolidated_df: pd.DataFrame) -> str:
    """
    Generate a single, human-readable explanation sentence
    for one anomaly.
    """

    if consolidated_df.empty:
        return "Anomalous behavior detected, but no dominant features identified."

    top = consolidated_df.sort_values(
        by="aggregated_score",
        ascending=False
    ).iloc[0]

    category = top["category"]
    score = top["aggregated_score"]
    feature = top.get("top_feature", None)

    base_text = CATEGORY_TEMPLATES.get(
        category,
        "Unusual system behavior detected"
    )

    phrase = severity_phrase(score)

    if feature:
        return (
            f"{base_text} driven primarily by {feature}, "
            f"which {phrase} suspicious activity."
        )
    else:
        return f"{base_text}, which {phrase} suspicious activity."


def deduplicate_anomalies(
    summaries: dict
) -> list:
    """
    Group similar anomaly summaries to reduce alert noise.

    Strategy (MVP-safe):
    - Group by high-level behavioral meaning (sentence prefix)
    - Count occurrences
    - Preserve traceability (example positions)

    Returns:
        List of deduplicated alert objects
    """

    groups = defaultdict(list)

    for pos, sentence in summaries.items():
        # Use first clause as behavior signature
        signature = sentence.split(",")[0].strip()
        groups[signature].append(pos)

    deduplicated_alerts = []
    for signature, positions in groups.items():
        deduplicated_alerts.append({
            "alert_type": signature,
            "count": len(positions),
            "example_positions": positions[:5]  # keep traceability
        })

    # Sort by frequency (most impactful first)
    deduplicated_alerts.sort(
        key=lambda x: x["count"],
        reverse=True
    )

    return deduplicated_alerts

def prioritize_alerts(deduplicated_alerts: list) -> list:
    """
    Final prioritization of deduplicated security incidents.

    MVP Strategy:
    - Higher frequency = higher priority
    - Assumes severity already encoded upstream
    - Simple, explainable, defensible

    Returns:
        Ordered list of prioritized alert objects
    """

    prioritized = sorted(
        deduplicated_alerts,
        key=lambda x: x["count"],
        reverse=True
    )

    # Assign explicit priority ranks
    for rank, alert in enumerate(prioritized, start=1):
        alert["priority_rank"] = rank

    return prioritized


from schemas import Alert

def normalize_severity(raw_score: float, all_scores: list[float], count: int) -> float:
    """
    Severity reflects:
    - How extreme the worst case is
    - How consistent the anomalies are
    - How frequent the behavior appears
    """

    if raw_score <= 0 or not all_scores:
        return 0.0

    # Log-scale raw scores (stability)
    log_scores = [math.log10(s + 1) for s in all_scores if s > 0]
    log_raw = math.log10(raw_score + 1)

    min_s = min(log_scores)
    max_s = max(log_scores)

    # Base impact (1–7)
    if max_s == min_s:
        impact = 4.0
    else:
        impact = 1 + 6 * ((log_raw - min_s) / (max_s - min_s))

    # Consistency boost (0–2)
    consistency = min(2.0, len(all_scores) / 5)

    # Frequency boost (0–1)
    frequency = min(1.0, math.log1p(count))

    severity = impact + consistency + frequency
    return round(min(10.0, severity), 2)


def build_alert_objects(
    deduplicated_alerts: list,
    consolidated_results: dict
) -> list:
    """
    Convert deduplicated alerts into Alert schema objects.
    Severity is derived from max aggregated score
    across contributing anomalies.
    """

    alert_objects = []

    for  alert in deduplicated_alerts:
        example_positions = alert["example_positions"]

        severities = []
        categories = []

        for pos in example_positions:
            df = consolidated_results.get(pos)
            if df is None or df.empty:
                continue

            top_row = df.iloc[0]
            severities.append(top_row["aggregated_score"])
            categories.append(top_row["category"])

        alert_obj = Alert(
            priority_rank=alert["priority_rank"],
            category=categories[0] if categories else "Unknown",
            severity= normalize_severity(
                raw_score=max(severities),
                all_scores=severities,
                count=alert["count"]
            ),

            count=alert["count"],
            examples=example_positions
        )

        alert_objects.append(alert_obj)

    return alert_objects

def make_json_safe(obj):
    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        return [make_json_safe(v) for v in obj.tolist()]

    if isinstance(obj, pd.DataFrame):
        return make_json_safe(obj.to_dict(orient="records"))

    if isinstance(obj, pd.Series):
        return make_json_safe(obj.to_dict())

    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]

    if isinstance(obj, datetime):
        return obj.isoformat()

    return str(obj)

def persist_results(
    prioritized_alerts: list,
    output_path: str = "final_alerts.json"
):
    payload = {
        "generated_at":datetime.now(timezone.utc).isoformat(),
        "alert_count": len(prioritized_alerts),
        "alerts": make_json_safe([asdict(a) for a in prioritized_alerts])
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Final prioritized alerts saved to: {output_path}")

# Explicit ID / label columns (safe & intentional)
ID_AND_LABEL_COLUMNS = [
        "customer_id",
        "user_id",
        "session_id",
        "event_id",
        "record_id",
        "label",
        "Label",
        "attack_cat",
        "Attack",
        "is_attack",
        "Target",
        "class"
        "target",
        "IsAnomaly"
        ]


from datetime import datetime, timezone

def run_pipeline(csv_path: str) -> dict:
    """
    Execute the full anomaly detection pipeline on a CSV file.
    Returns JSON-safe, production-ready output.
    """

    # -----------------------------
    # Load data
    # -----------------------------
    df = load_dataset(csv_path)

    # 🛡️ GUARD 1: Semantic empty-file exit
    if df.empty:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
            "metrics": {
                "total_rows": 0,
                "anomaly_rows_detected": 0,
                "anomaly_ratio_percent": 0.0,
                "unique_behaviors_detected": 0,
                "alerts_after_deduplication": 0,
            },
            "alerts": [],
            "note": "Uploaded file contained no rows. No analysis performed."
        }

    # -----------------------------
    # Feature selection & cleaning
    # -----------------------------
    numeric_df = extract_numeric_features(
        df,
        exclude_columns=auto_exclude_id_like_columns(df)
    )

    numeric_df = clean_data(numeric_df)
    numeric_df = numeric_df.reset_index(drop=True)

    # -----------------------------
    # Scaling
    # -----------------------------
    scaled_data = scale_features(numeric_df)

    # -----------------------------
    # Day-2: Anomaly scoring
    # -----------------------------
    anomaly_scores = generate_anomaly_scores(scaled_data)

    # -----------------------------
    # Day-2: IQR detection
    # -----------------------------
    iqr_results = detect_anomalies_iqr(anomaly_scores)

    anomaly_indices = iqr_results["anomaly_indices"]
    total_rows = len(df)

    # 🛡️ GUARD 2: Defensive math
    anomaly_ratio_percent = (
        round(100 * len(anomaly_indices) / total_rows, 2)
        if total_rows > 0 else 0.0
    )

    # -----------------------------
    # Early exit if no anomalies
    # -----------------------------
    if len(anomaly_indices) == 0:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
            "metrics": {
                "total_rows": total_rows,
                "anomaly_rows_detected": 0,
                "anomaly_ratio_percent": 0.0,
                "unique_behaviors_detected": 0,
                "alerts_after_deduplication": 0,
            },
            "alerts": [],
            "note": "No significant anomalies detected."
        }

    # -----------------------------
    # Day-3: Rank first (FAST)
    # -----------------------------
    ranked_positions = rank_anomalies_fast(
        anomaly_scores=anomaly_scores,
        anomaly_indices=anomaly_indices,
        top_k=20
    )

    # -----------------------------
    # Explain top anomalies
    # -----------------------------
    baseline = compute_mad_baseline(numeric_df)
    explanations = {
        pos: explain_anomaly_mad(numeric_df, pos, baseline)
        for pos in ranked_positions
    }

    # -----------------------------
    # Feature consolidation
    # -----------------------------
    consolidated_results = {
        pos: consolidate_features(exp_df, FEATURE_GROUPS)
        for pos, exp_df in explanations.items()
    }

    # -----------------------------
    # Summaries
    # -----------------------------
    summaries = {
        pos: generate_anomaly_summary(df)
        for pos, df in consolidated_results.items()
    }

    # -----------------------------
    # Deduplication + prioritization
    # -----------------------------
    deduplicated_alerts = deduplicate_anomalies(summaries)
    prioritized_alerts = prioritize_alerts(deduplicated_alerts)

    # 🟢 ADD THIS BACK: It connects the math scores to the alerts
    final_alerts = build_alert_objects(
        deduplicated_alerts=prioritized_alerts,
        consolidated_results=consolidated_results
    )
    # -----------------------------
    # Final payload
    # -----------------------------
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
        "metrics": {
            "total_rows": total_rows,
            "anomaly_rows_detected": len(anomaly_indices),
            "anomaly_ratio_percent": anomaly_ratio_percent,
            "unique_behaviors_detected": len(summaries),
            "alerts_after_deduplication": len(final_alerts),
        },
        "alerts": [asdict(alert) for alert in final_alerts],

    }

    return make_json_safe(payload)

def main():
    # -----------------------------
    # Day-1 Pipeline Execution
    # -----------------------------
    DATA_PATH = "data/test_wed_data.csv"

    # Explicit ID / label columns (safe & intentional)
    ID_AND_LABEL_COLUMNS = [
        "customer_id",
        "user_id",
        "session_id",
        "event_id",
        "record_id",
        "label",
        "Label",
        "attack_cat",
        "Attack",
        "is_attack",
        "Target",
        "class"
        "target",
        "IsAnomaly"
        ]
    # ----------------------------------
    # Day-1: Load & prepare data
    # ----------------------------------

    df = load_dataset(DATA_PATH)

    numeric_df = extract_numeric_features(
        df,
        exclude_columns=ID_AND_LABEL_COLUMNS
    )

    numeric_df = clean_data(numeric_df)

    # CRITICAL: index safety for iloc
    numeric_df = numeric_df.reset_index(drop=True)

    scaled_data = scale_features(numeric_df)

    # -------------------------------
    # Day-2 Step-1: Anomaly Scores
    # -------------------------------
    anomaly_scores = generate_anomaly_scores(scaled_data)
    print("Sample anomaly scores:", anomaly_scores[:10])

    # -------------------------------
    # Day-2 Step-2: IQR-based Detection
    # -------------------------------
    iqr_results = detect_anomalies_iqr(anomaly_scores)

    print("\nIQR Detection Summary:")
    print("Anomaly ratio:", iqr_results["anomaly_ratio"])
    print("Total anomalies:", len(iqr_results["anomaly_indices"]))

    # Day-2 Step-3: Prepare Explanation Baseline (MAD)
    # IMPORTANT: NO explanations here

    # SAFETY: ensure positional alignment with model arrays
    numeric_df = numeric_df.reset_index(drop=True)

    # Compute baseline ONCE (performance fix)
    baseline = compute_mad_baseline(numeric_df)

    # Day-3 Step-1: Rank anomalies
    # ----------------------------------

    TOP_K_ANOMALIES = 50

    ranked_positions = rank_anomalies_fast(
        anomaly_scores=anomaly_scores,
        anomaly_indices=iqr_results["anomaly_indices"],
        top_k=TOP_K_ANOMALIES
    )

    print(f"Top {len(ranked_positions)} anomalies selected for explanation")
    # ----------------------------------
    # Day-3 Step-2: Explain top anomalies
    # ----------------------------------

    # Compute baseline ONCE

    explanations = {}

    for pos in ranked_positions:
      explanations[pos] = explain_anomaly_mad(
        numeric_df=numeric_df,
        anomaly_pos=pos,
        baseline=baseline,
        top_k=5
    )

    # ----------------------------------
    # Day-3 Step-2: Feature Consolidation
    # ----------------------------------
    consolidated_results = {}
    for pos, exp_df in explanations.items():
        consolidated_results[pos] = consolidate_features(
            explanation_df=exp_df,
            feature_groups=FEATURE_GROUPS
        )

    # ----------------------------------
    # Day-3 Step-3: Natural-language summaries
    # ----------------------------------
    summaries = {}

    for pos, consolidated_df in consolidated_results.items():
        summaries[pos] = generate_anomaly_summary(consolidated_df)

    # ----------------------------------
    # Day-3 Step-4: Deduplication
    # ----------------------------------

    deduplicated_alerts = deduplicate_anomalies(summaries)

    print("\nDeduplicated alerts:")
    for alert in deduplicated_alerts:
        print(
            f"{alert['alert_type']} "
            f"(count={alert['count']}, examples={alert['example_positions']})"
        )

    # -------------------------------
    # Day-3 Step-5: Prioritize & Persist
    # -------------------------------
    final_prioritized_alerts = prioritize_alerts(deduplicated_alerts)
    alert_objects = build_alert_objects(final_prioritized_alerts,consolidated_results)
    persist_results(alert_objects)

if __name__ == "__main__":
    main()



