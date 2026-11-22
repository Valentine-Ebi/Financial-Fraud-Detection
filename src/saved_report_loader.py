from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = {
    "step", "type", "amount",
    "fraud_probability", "predicted_fraud"
}

AMOUNT_LABELS = [
    "Below 1K", "1K - 10K", "10K - 100K",
    "100K - 1M", "1M - 10M", "10M+"
]

PROBABILITY_LABELS = [
    "0 - 1%", "1 - 10%", "10 - 50%",
    "50 - 90%", "90 - 99%", "99 - 100%"
]

AMOUNT_EDGES = np.array([
    0, 1000, 10000, 100000,
    1000000, 10000000, np.inf
])

PROBABILITY_EDGES = np.array([
    0, .01, .10, .50, .90, .99, np.inf
])


def load_saved_prediction_report(
    report_path,
    reports_dir="Reports",
    chunk_size=50000,
):
    """Reconstruct dashboard results from a saved prediction CSV."""

    root = Path(reports_dir).resolve()
    path = Path(report_path).resolve()

    if (
        path.parent != root
        or not path.name.startswith("fraud_predictions_")
        or path.suffix.lower() != ".csv"
    ):
        raise ValueError(
            "Select a prediction CSV from the Reports folder."
        )

    if not path.is_file():
        raise FileNotFoundError(
            "The selected prediction report does not exist."
        )

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    columns = pd.read_csv(path, nrows=0).columns
    missing = REQUIRED.difference(columns)

    if missing:
        raise ValueError(
            "Missing report columns: "
            + ", ".join(sorted(missing))
        )

    total = 0
    flagged_total = 0
    flagged_amount = 0.0
    legitimate_amount = 0.0

    type_counts = {}
    flagged_type_counts = {}

    amount_legitimate = np.zeros(6, dtype=np.int64)
    amount_flagged = np.zeros(6, dtype=np.int64)
    prob_counts = np.zeros(6, dtype=np.int64)

    preview_parts = []
    flagged_parts = []

    preview_count = 0
    flagged_preview_count = 0

    for chunk in pd.read_csv(
        path, chunksize=chunk_size
    ):
        if chunk.empty:
            continue

        amount = pd.to_numeric(
            chunk["amount"], errors="coerce"
        )

        probability = pd.to_numeric(
            chunk["fraud_probability"], errors="coerce"
        )

        predicted = pd.to_numeric(
            chunk["predicted_fraud"], errors="coerce"
        )

        invalid = (
            amount.isna().any()
            or probability.isna().any()
            or predicted.isna().any()
            or (~predicted.isin((0, 1))).any()
            or (~np.isfinite(amount)).any()
            or (amount < 0).any()
            or (~np.isfinite(probability)).any()
            or ((probability < 0) | (probability > 1)).any()
            or chunk["type"].isna().any()
        )

        if invalid:
            raise ValueError(
                "Saved report contains invalid prediction data."
            )

        flags = predicted.eq(1)
        legit = ~flags

        total += len(chunk)
        flagged_total += int(flags.sum())

        flagged_amount += float(
            amount[flags].sum()
        )

        legitimate_amount += float(
            amount[legit].sum()
        )

        for kind, count in (
            chunk["type"].value_counts().items()
        ):
            type_counts[kind] = (
                type_counts.get(kind, 0) + int(count)
            )

        for kind, count in (
            chunk.loc[flags, "type"].value_counts().items()
        ):
            flagged_type_counts[kind] = (
                flagged_type_counts.get(kind, 0)
                + int(count)
            )

        amount_legitimate += np.histogram(
            amount[legit].to_numpy(),
            bins=AMOUNT_EDGES
        )[0]

        amount_flagged += np.histogram(
            amount[flags].to_numpy(),
            bins=AMOUNT_EDGES
        )[0]

        prob_counts += np.histogram(
            probability.to_numpy(),
            bins=PROBABILITY_EDGES
        )[0]

        if preview_count < 1000:
            part = chunk.head(
                1000 - preview_count
            ).copy()

            preview_parts.append(part)
            preview_count += len(part)

        if flagged_preview_count < 1000:
            part = chunk.loc[flags].head(
                1000 - flagged_preview_count
            ).copy()

            flagged_parts.append(part)
            flagged_preview_count += len(part)

    if total == 0:
        raise ValueError(
            "Saved report contains no transactions."
        )

    legitimate_count = total - flagged_total

    return {
        "total_transactions": total,

        "flagged_transactions": flagged_total,

        "flagged_rate": (
            flagged_total / total * 100
        ),

        "flagged_amount": flagged_amount,

        "legitimate_amount_total": legitimate_amount,

        "average_legitimate_amount": (
            legitimate_amount / legitimate_count
            if legitimate_count else 0.0
        ),

        "average_flagged_amount": (
            flagged_amount / flagged_total
            if flagged_total else 0.0
        ),

        "amount_distribution": [
            {
                "Amount Range": label,
                "Legitimate": int(
                    amount_legitimate[i]
                ),
                "Flagged": int(
                    amount_flagged[i]
                ),
            }
            for i, label in enumerate(AMOUNT_LABELS)
        ],

        "probability_distribution": [
            {
                "Probability Range": label,
                "Transactions": int(prob_counts[i]),
            }
            for i, label in enumerate(PROBABILITY_LABELS)
        ],

        "transaction_type_summary": [
            {
                "Transaction Type": kind,
                "Total": count,
                "Flagged": flagged_type_counts.get(
                    kind, 0
                ),
                "Flagged Rate (%)": round(
                    flagged_type_counts.get(
                        kind, 0
                    ) / count * 100,
                    4
                ),
            }
            for kind, count in sorted(
                type_counts.items()
            )
        ],

        "result_preview": pd.concat(
            preview_parts, ignore_index=True
        ),

        "flagged_preview": (
            pd.concat(
                flagged_parts, ignore_index=True
            )
            if flagged_parts
            else pd.DataFrame(columns=columns)
        ),

        "output_path": str(path),
    }
