from pathlib import Path

import numpy as np
import pandas as pd

from src.predict import load_model_bundle, predict_fraud


def process_large_csv(
    input_path,
    output_path,
    chunk_size=50000,
):
    """
    Process transactions in batches without loading
    the complete CSV dataset into memory.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Input and output CSV paths must be different."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_bundle = load_model_bundle()

    total_transactions = 0
    total_flagged = 0
    flagged_amount = 0.0

    type_counts = {}
    flagged_type_counts = {}

    legitimate_amount_total = 0.0
    legitimate_count = 0


    result_preview = []
    flagged_preview = []

    amount_edges = np.array([
        0, 1000, 10000, 100000,
        1000000, 10000000, np.inf
    ])

    amount_labels = [
        "Below 1K",
        "1K - 10K",
        "10K - 100K",
        "100K - 1M",
        "1M - 10M",
        "10M+",
    ]

    probability_edges = np.array([
        0, 0.01, 0.10, 0.50,
        0.90, 0.99, np.inf
    ])

    probability_labels = [
        "0 - 1%",
        "1 - 10%",
        "10 - 50%",
        "50 - 90%",
        "90 - 99%",
        "99 - 100%",
    ]

    legitimate_amount_counts = np.zeros(6, dtype=np.int64)
    flagged_amount_counts = np.zeros(6, dtype=np.int64)
    probability_counts = np.zeros(6, dtype=np.int64)

    first_chunk = True

    try:
        for chunk in pd.read_csv(
            input_path,
            chunksize=chunk_size,
        ):
            predictions = predict_fraud(
                chunk,
                model_bundle,
            )

            # Save results incrementally
            predictions.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False

            total_transactions += len(predictions)

            flagged = predictions[
                predictions["predicted_fraud"] == 1
            ]

            total_flagged += len(flagged)

            flagged_amount += flagged["amount"].sum()

            legitimate = predictions[
                predictions["predicted_fraud"] == 0
            ]

            legitimate_count += len(legitimate)

            legitimate_amount_total += float(
                legitimate["amount"].sum()
            )

            for transaction_type, count in (
                predictions["type"].value_counts().items()
            ):
                type_counts[transaction_type] = (
                    type_counts.get(transaction_type, 0)
                    + int(count)
                )

            for transaction_type, count in (
                flagged["type"].value_counts().items()
            ):
                flagged_type_counts[transaction_type] = (
                    flagged_type_counts.get(transaction_type, 0)
                    + int(count)
                )

            legitimate_amounts = predictions.loc[
                predictions["predicted_fraud"] == 0,
                "amount"
            ].to_numpy()

            flagged_amounts = flagged["amount"].to_numpy()

            legitimate_amount_counts += np.histogram(
                legitimate_amounts,
                bins=amount_edges,
            )[0]

            flagged_amount_counts += np.histogram(
                flagged_amounts,
                bins=amount_edges,
            )[0]

            probability_counts += np.histogram(
                predictions["fraud_probability"].to_numpy(),
                bins=probability_edges,
            )[0]

            # Keep only small previews in memory
            if len(result_preview) < 1000:
                remaining = 1000 - len(result_preview)
                result_preview.extend(
                    predictions.head(remaining).to_dict(
                        orient="records"
                    )
                )

            if len(flagged_preview) < 1000:
                remaining = 1000 - len(flagged_preview)
                flagged_preview.extend(
                    flagged.head(remaining).to_dict(
                        orient="records"
                    )
                )

            print(
                f"Processed {total_transactions:,} "
                f"transactions..."
            )

        if total_transactions == 0:
            raise ValueError(
                "The input CSV contains no transactions."
            )

    except Exception:
        # Remove incomplete results after a failed batch.
        output_path.unlink(missing_ok=True)
        raise

    flagged_rate = (
        total_flagged / total_transactions * 100
    )

    return {
        "total_transactions": total_transactions,
        "flagged_transactions": total_flagged,
        "flagged_rate": flagged_rate,
        "flagged_amount": float(flagged_amount),
        "legitimate_amount_total": float(
            legitimate_amount_total
        ),
        "average_legitimate_amount": (
            legitimate_amount_total / legitimate_count
            if legitimate_count > 0 else 0.0
        ),
        "average_flagged_amount": (
            flagged_amount / total_flagged
            if total_flagged > 0 else 0.0
        ),
        "amount_distribution": [
            {
                "Amount Range": label,
                "Legitimate": int(legitimate_amount_counts[i]),
                "Flagged": int(flagged_amount_counts[i]),
            }
            for i, label in enumerate(amount_labels)
        ],
        "probability_distribution": [
            {
                "Probability Range": label,
                "Transactions": int(probability_counts[i]),
            }
            for i, label in enumerate(probability_labels)
        ],
        "transaction_type_summary": [
            {
                "Transaction Type": transaction_type,
                "Total": count,
                "Flagged": flagged_type_counts.get(
                    transaction_type, 0
                ),
                "Flagged Rate (%)": round(
                    flagged_type_counts.get(
                        transaction_type, 0
                    ) / count * 100, 4
                ),
            }
            for transaction_type, count in sorted(
                type_counts.items()
            )
        ],
        "result_preview": pd.DataFrame(result_preview),
        "flagged_preview": pd.DataFrame(flagged_preview),
        "output_path": str(output_path),
    }

