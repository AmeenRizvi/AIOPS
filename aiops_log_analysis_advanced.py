"""
AIOps Log Analysis and Anomaly Detection
---------------------------------------
An expanded, modular version of the original script.

IMPORTANT:
The original analysis logic is intentionally preserved:
- Log parsing: split(" ", 3), timestamp = first two fields
- Level mapping: INFO=1, WARNING=2, ERROR=3, CRITICAL=4, unknown=0
- Message length: len(message)
- Severity keywords and scores are unchanged
- IsolationForest: contamination=0.08, random_state=42
- Model features: level_score, message_length, severity_score

Additional functionality is limited to organization, validation, reporting,
logging, command-line options, and extra visualizations.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from colorama import Fore, Style, init
from sklearn.ensemble import IsolationForest
from tabulate import tabulate


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

APP_NAME = "AIOps Log Analyzer"
DEFAULT_LOG_FILE = "system_logs.txt"
DEFAULT_OUTPUT_DIR = "aiops_output"

LEVEL_MAPPING = {
    "INFO": 1,
    "WARNING": 2,
    "ERROR": 3,
    "CRITICAL": 4,
}

MODEL_FEATURES = [
    "level_score",
    "message_length",
    "severity_score",
]

MODEL_CONTAMINATION = 0.08
MODEL_RANDOM_STATE = 42

CHART_DPI = 150
CHART_STYLE = "ggplot"

init(autoreset=True)


# ---------------------------------------------------------------------
# 2. Logging and console helpers
# ---------------------------------------------------------------------

def configure_logging(output_dir: Path) -> None:
    """Configure application logging to both console and a file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "aiops_analysis.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def print_header(title: str) -> None:
    """Print a consistent section heading."""
    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * 75)
    print(f" {title}")
    print("=" * 75 + Style.RESET_ALL)


def print_success(message: str) -> None:
    print(Fore.GREEN + f"[SUCCESS] {message}" + Style.RESET_ALL)


def print_warning(message: str) -> None:
    print(Fore.YELLOW + f"[WARNING] {message}" + Style.RESET_ALL)


def print_error(message: str) -> None:
    print(Fore.RED + f"[ERROR] {message}" + Style.RESET_ALL)


# ---------------------------------------------------------------------
# 3. Read and parse logs
# ---------------------------------------------------------------------

def read_log_file(log_file_path: Path) -> list[str]:
    """Read raw log lines from the input file."""
    if not log_file_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_file_path}")

    if not log_file_path.is_file():
        raise ValueError(f"Input path is not a file: {log_file_path}")

    with log_file_path.open("r", encoding="utf-8", errors="replace") as file:
        logs = file.readlines()

    logging.info("Read %d raw lines from %s", len(logs), log_file_path)
    return logs


def parse_logs(logs: list[str]) -> pd.DataFrame:
    """
    Parse log lines using the same parsing rule as the original script.

    Expected format:
    YYYY-MM-DD HH:MM:SS LEVEL message text
    """
    data: list[list[str]] = []
    skipped_lines = 0

    for log in logs:
        parts = log.strip().split(" ", 3)

        if len(parts) < 4:
            skipped_lines += 1
            continue

        timestamp = parts[0] + " " + parts[1]
        level = parts[2]
        message = parts[3]

        data.append([timestamp, level, message])

    df = pd.DataFrame(data, columns=["timestamp", "level", "message"])

    # Preserve original timestamp conversion and invalid-row removal.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_timestamps = int(df["timestamp"].isna().sum())
    df.dropna(subset=["timestamp"], inplace=True)

    logging.info("Parsed log records: %d", len(df))
    logging.info("Skipped malformed lines: %d", skipped_lines)
    logging.info("Dropped invalid timestamps: %d", invalid_timestamps)

    return df


# ---------------------------------------------------------------------
# 4. Feature engineering
# ---------------------------------------------------------------------

def detect_severity(msg: str) -> int:
    """
    Assign severity using the exact keyword rules from the original script.
    """
    msg_lower = msg.lower()

    if any(word in msg_lower for word in ["failed", "error", "critical", "panic"]):
        return 4
    elif any(word in msg_lower for word in ["warning", "slow", "timeout"]):
        return 3
    else:
        return 1


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the same three model features as the original script."""
    if df.empty:
        raise ValueError("No valid log records were found after parsing.")

    result = df.copy()

    result["level_score"] = (
        result["level"].map(LEVEL_MAPPING).fillna(0)
    )
    result["message_length"] = result["message"].apply(len)
    result["severity_score"] = result["message"].apply(detect_severity)

    logging.info("Feature engineering completed.")
    logging.info("Model features: %s", ", ".join(MODEL_FEATURES))

    return result


# ---------------------------------------------------------------------
# 5. Isolation Forest anomaly detection
# ---------------------------------------------------------------------

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the same Isolation Forest model and use the same feature columns,
    contamination value, and random state as the original script.
    """
    if df.empty:
        raise ValueError("Cannot run anomaly detection on an empty dataset.")

    model = IsolationForest(
        contamination=MODEL_CONTAMINATION,
        random_state=MODEL_RANDOM_STATE,
    )

    result = df.copy()

    result["anomaly"] = model.fit_predict(result[MODEL_FEATURES])
    result["is_anomaly"] = result["anomaly"].apply(
        lambda value: "❌ Anomaly" if value == -1 else "✅ Normal"
    )

    logging.info(
        "Isolation Forest completed. Contamination=%s, random_state=%s",
        MODEL_CONTAMINATION,
        MODEL_RANDOM_STATE,
    )

    return result


# ---------------------------------------------------------------------
# 6. Report generation
# ---------------------------------------------------------------------

def build_summary(df: pd.DataFrame, anomalies: pd.DataFrame) -> dict[str, Any]:
    """Build summary metrics from the analyzed records."""
    total_logs = len(df)
    anomaly_count = len(anomalies)

    level_counts = df["level"].value_counts().to_dict()

    return {
        "application": APP_NAME,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_logs": total_logs,
        "detected_anomalies": anomaly_count,
        "normal_logs": total_logs - anomaly_count,
        "anomaly_percentage": (
            round((anomaly_count / total_logs) * 100, 2)
            if total_logs else 0
        ),
        "log_level_counts": {
            str(level): int(count)
            for level, count in level_counts.items()
        },
        "model": {
            "name": "IsolationForest",
            "contamination": MODEL_CONTAMINATION,
            "random_state": MODEL_RANDOM_STATE,
            "features": MODEL_FEATURES,
        },
    }


def save_csv_reports(
    df: pd.DataFrame,
    anomalies: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save the complete analyzed dataset and anomaly-only report."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    full_report = output_dir / f"full_log_analysis_{timestamp}.csv"
    anomaly_report = output_dir / f"anomalies_report_{timestamp}.csv"

    df.to_csv(full_report, index=False)
    anomalies.to_csv(anomaly_report, index=False)

    logging.info("Full analysis CSV saved: %s", full_report)
    logging.info("Anomaly CSV saved: %s", anomaly_report)

    return full_report, anomaly_report


def save_json_summary(summary: dict[str, Any], output_dir: Path) -> Path:
    """Save summary metrics and model configuration as JSON."""
    summary_file = output_dir / "analysis_summary.json"

    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    logging.info("JSON summary saved: %s", summary_file)
    return summary_file


def display_anomalies(anomalies: pd.DataFrame) -> None:
    """Print detected anomalies in a readable table."""
    print_header("DETECTED LOG ANOMALIES")

    columns = [
        "timestamp",
        "level",
        "message",
        "severity_score",
        "message_length",
        "is_anomaly",
    ]

    if anomalies.empty:
        print_success("No anomalies detected.")
        return

    print(
        tabulate(
            anomalies[columns],
            headers="keys",
            tablefmt="psql",
            showindex=False,
        )
    )


def display_summary(summary: dict[str, Any]) -> None:
    """Display a concise summary in the terminal."""
    print_header("ANALYSIS SUMMARY")

    summary_rows = [
        ["Total Logs", summary["total_logs"]],
        ["Detected Anomalies", summary["detected_anomalies"]],
        ["Normal Logs", summary["normal_logs"]],
        ["Anomaly Percentage", f'{summary["anomaly_percentage"]}%'],
        ["Model", summary["model"]["name"]],
        ["Contamination", summary["model"]["contamination"]],
    ]

    print(tabulate(summary_rows, headers=["Metric", "Value"], tablefmt="rounded_grid"))

    print()
    print(Fore.CYAN + Style.BRIGHT + "Log Level Distribution" + Style.RESET_ALL)

    level_rows = [
        [level, count]
        for level, count in summary["log_level_counts"].items()
    ]

    if level_rows:
        print(tabulate(level_rows, headers=["Level", "Count"], tablefmt="simple"))
    else:
        print("No log-level data available.")


# ---------------------------------------------------------------------
# 7. Visualization
# ---------------------------------------------------------------------

def save_log_level_chart(df: pd.DataFrame, output_dir: Path) -> Path:
    """Save log-level frequency chart."""
    counts = df["level"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))
    counts.plot(kind="bar", ax=ax)

    ax.set_title("Log Level Frequency", fontsize=14, fontweight="bold")
    ax.set_xlabel("Log Level")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=0)
    fig.tight_layout()

    output_file = output_dir / "log_level_frequency.png"
    fig.savefig(output_file, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)

    logging.info("Log-level chart saved: %s", output_file)
    return output_file


def save_anomaly_distribution_chart(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Visualize normal records versus detected anomalies."""
    counts = df["is_anomaly"].value_counts()

    fig, ax = plt.subplots(figsize=(7, 5))
    counts.plot(kind="bar", ax=ax)

    ax.set_title("Normal Logs vs Detected Anomalies", fontsize=13, fontweight="bold")
    ax.set_xlabel("Detection Result")
    ax.set_ylabel("Number of Logs")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=0)
    fig.tight_layout()

    output_file = output_dir / "anomaly_distribution.png"
    fig.savefig(output_file, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)

    logging.info("Anomaly distribution chart saved: %s", output_file)
    return output_file


def save_timeline_chart(df: pd.DataFrame, output_dir: Path) -> Path:
    """Visualize log volume over time using hourly buckets."""
    timeline = (
        df.set_index("timestamp")
        .resample("h")
        .size()
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(timeline.index, timeline.values, marker="o", linewidth=1.8)

    ax.set_title("Log Volume Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Number of Logs")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_file = output_dir / "log_volume_timeline.png"
    fig.savefig(output_file, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)

    logging.info("Timeline chart saved: %s", output_file)
    return output_file


def save_severity_chart(df: pd.DataFrame, output_dir: Path) -> Path:
    """Visualize the frequency of engineered severity scores."""
    counts = df["severity_score"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=ax)

    ax.set_title("Severity Score Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Severity Score")
    ax.set_ylabel("Number of Logs")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=0)
    fig.tight_layout()

    output_file = output_dir / "severity_distribution.png"
    fig.savefig(output_file, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)

    logging.info("Severity chart saved: %s", output_file)
    return output_file


def generate_visualizations(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate all charts without changing the detection results."""
    plt.style.use(CHART_STYLE)

    charts = [
        save_log_level_chart(df, output_dir),
        save_anomaly_distribution_chart(df, output_dir),
        save_timeline_chart(df, output_dir),
        save_severity_chart(df, output_dir),
    ]

    return charts


# ---------------------------------------------------------------------
# 8. Command-line arguments
# ---------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze system logs and detect anomalies using Isolation Forest."
    )

    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_LOG_FILE,
        help=f"Input log file (default: {DEFAULT_LOG_FILE})",
    )

    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# 9. Main application workflow
# ---------------------------------------------------------------------

def main() -> int:
    args = parse_arguments()

    log_file_path = Path(args.input).expanduser()
    output_dir = Path(args.output).expanduser()

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir)

    print_header(APP_NAME)
    logging.info("Starting analysis.")
    logging.info("Input file: %s", log_file_path.resolve())
    logging.info("Output directory: %s", output_dir.resolve())

    try:
        # Step 1: Read and parse logs.
        print_header("STEP 1 - READING AND PARSING LOGS")
        raw_logs = read_log_file(log_file_path)
        df = parse_logs(raw_logs)

        if df.empty:
            raise ValueError("The input file contains no valid log records.")

        print_success(f"Loaded {len(df)} valid log records.")

        # Step 2: Feature engineering.
        print_header("STEP 2 - FEATURE ENGINEERING")
        df = engineer_features(df)
        print_success("Created level_score, message_length, and severity_score.")

        # Step 3: Anomaly detection.
        print_header("STEP 3 - ISOLATION FOREST")
        df = detect_anomalies(df)

        anomalies = df[df["is_anomaly"] == "❌ Anomaly"].copy()
        logging.info("Detected %d anomalies.", len(anomalies))

        # Step 4: Display detected anomalies.
        display_anomalies(anomalies)

        # Step 5: Save CSV reports and summary.
        print_header("STEP 4 - GENERATING REPORTS")
        full_report, anomaly_report = save_csv_reports(
            df,
            anomalies,
            output_dir,
        )

        summary = build_summary(df, anomalies)
        summary_file = save_json_summary(summary, output_dir)

        # Step 6: Generate visualizations.
        print_header("STEP 5 - GENERATING VISUALIZATIONS")
        charts = generate_visualizations(df, output_dir)

        # Step 7: Display summary and output locations.
        display_summary(summary)

        print_header("GENERATED FILES")
        output_files = [full_report, anomaly_report, summary_file] + charts
        output_files.append(output_dir / "aiops_analysis.log")

        for output_file in output_files:
            print(f"  - {output_file}")

        print()
        print_success("Analysis complete!")
        logging.info("Analysis completed successfully.")

        return 0

    except (FileNotFoundError, ValueError, OSError) as error:
        print_error(str(error))
        logging.exception("Analysis failed: %s", error)
        return 1

    except Exception as error:
        print_error(f"Unexpected error: {error}")
        logging.exception("Unexpected application error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
