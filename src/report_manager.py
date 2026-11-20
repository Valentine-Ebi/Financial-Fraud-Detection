from pathlib import Path
from datetime import datetime

import pandas as pd


REPORT_PATTERNS = {
    "Prediction": "fraud_predictions_*.csv",
    "Investigation": "investigation_*.csv",
}


def list_generated_reports(report_dir):
    """
    List application-generated prediction and investigation
    CSV reports without reading their contents.
    """

    report_dir = Path(report_dir)

    if not report_dir.is_dir():
        return pd.DataFrame(
            columns=[
                "Filename",
                "Report Type",
                "Size (MB)",
                "Created/Modified",
                "Path",
            ]
        )

    records = []

    for report_type, pattern in REPORT_PATTERNS.items():

        for path in report_dir.glob(pattern):

            # Do not follow symbolic links.
            if path.is_symlink() or not path.is_file():
                continue

            file_stats = path.stat()

            records.append({
                "Filename": path.name,
                "Report Type": report_type,
                "Size (MB)": round(
                    file_stats.st_size / (1024 ** 2), 2
                ),
                "Created/Modified": datetime.fromtimestamp(
                    file_stats.st_mtime
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "Path": str(path.resolve()),
            })

    if not records:
        return pd.DataFrame(
            columns=[
                "Filename",
                "Report Type",
                "Size (MB)",
                "Created/Modified",
                "Path",
            ]
        )

    reports = pd.DataFrame(records)

    return reports.sort_values(
        "Created/Modified",
        ascending=False,
    ).reset_index(drop=True)


def delete_generated_report(
    report_dir,
    filename,
    active_reports=None,
    confirmed=False,
):
    """
    Safely delete one application-generated CSV report.

    Requires explicit confirmation and protects active reports.
    """

    import re

    report_dir = Path(report_dir).resolve()

    if not report_dir.is_dir():
        raise FileNotFoundError(
            "Report directory does not exist."
        )

    if not isinstance(filename, str):
        raise ValueError("Invalid report filename.")

    valid_pattern = (
        r"(?:fraud_predictions|investigation)_"
        r"[0-9a-f]{12}\.csv"
    )

    if re.fullmatch(valid_pattern, filename) is None:
        raise ValueError(
            "Only application-generated reports can be deleted."
        )

    target = report_dir / filename

    if target.is_symlink():
        raise ValueError(
            "Symbolic links cannot be deleted."
        )

    if not target.is_file():
        raise FileNotFoundError(
            f"Report not found: {filename}"
        )

    if target.resolve().parent != report_dir:
        raise ValueError(
            "Report is outside the permitted directory."
        )

    protected_paths = {
        Path(item).resolve()
        for item in (active_reports or [])
    }

    if target.resolve() in protected_paths:
        raise PermissionError(
            "This report is currently active and cannot be deleted."
        )

    if confirmed is not True:
        raise PermissionError(
            "Explicit deletion confirmation is required."
        )

    target.unlink()

    return {
        "deleted": True,
        "filename": filename,
    }
