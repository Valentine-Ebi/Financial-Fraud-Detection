# CLOUD_DOWNLOAD_OWNERSHIP_CHECK_V1
"""Download private Supabase reports into an authenticated user's cache."""

import re
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

from src.cloud_report_manager import (
    FILENAME_PATTERN,
    _authenticated_account_id,
    list_cloud_reports,
)

MAX_REPORT_BYTES = 20 * 1024 * 1024



# SUPABASE_DIRECT_DOWNLOAD_V1
def download_cloud_report_bytes(filename):
    """Retrieve an account-owned CSV directly from Supabase."""

    account_id = _authenticated_account_id()

    if not isinstance(filename, str):
        raise ValueError("Invalid report filename.")

    if FILENAME_PATTERN.fullmatch(filename) is None:
        raise ValueError("Invalid generated report filename.")

    # Only allow reports belonging to the signed-in account.
    inventory = list_cloud_reports()

    if filename not in inventory["Filename"].values:
        raise PermissionError(
            "Report is not available in your cloud account."
        )

    settings = st.secrets["supabase"]

    url = str(settings["url"]).strip().rstrip("/")
    key = str(settings["secret_key"]).strip()
    bucket = str(settings["bucket"]).strip()

    if not re.fullmatch(
        r"https://[a-z0-9-]+\.supabase\.co",
        url,
    ):
        raise ValueError("Invalid Supabase project URL.")

    if not key.startswith("sb_secret_"):
        raise ValueError("Invalid Supabase secret key.")

    if bucket != "fraud-reports":
        raise ValueError("Unexpected storage bucket.")

    object_path = f"users/{account_id}/{filename}"

    request = urllib.request.Request(
        f"{url}/storage/v1/object/{bucket}/{object_path}",
        headers={"apikey": key},
        method="GET",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:
            data = response.read(MAX_REPORT_BYTES + 1)

    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Cloud download failed (HTTP {exc.code})."
        ) from None

    if not data:
        raise ValueError("Downloaded report is empty.")

    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(
            "Report exceeds the 20 MB download limit."
        )

    return data


def download_cloud_report(filename, destination_dir=None):
    """Download an account-owned report without overwriting local files."""

    account_id = _authenticated_account_id()

    if not isinstance(filename, str):
        raise ValueError("Invalid report filename.")

    if FILENAME_PATTERN.fullmatch(filename) is None:
        raise ValueError("Invalid generated report filename.")

    # Verify ownership using the authenticated user's cloud inventory.
    inventory = list_cloud_reports()

    if filename not in inventory["Filename"].values:
        raise PermissionError(
            "Report is not available in your cloud account."
        )

    project_dir = Path(__file__).resolve().parent.parent
    allowed_dir = (
        project_dir / "Reports" / "users" / account_id
    ).resolve()

    if destination_dir is not None:
        if Path(destination_dir).resolve() != allowed_dir:
            raise PermissionError("Invalid account destination directory.")

    allowed_dir.mkdir(parents=True, exist_ok=True)

    target = allowed_dir / filename

    if target.is_symlink():
        raise ValueError("Symbolic links are not permitted.")

    if target.exists():
        raise FileExistsError(
            "A local file already has this report filename."
        )

    settings = st.secrets["supabase"]

    url = str(settings["url"]).strip().rstrip("/")
    key = str(settings["secret_key"]).strip()
    bucket = str(settings["bucket"]).strip()

    if not re.fullmatch(
        r"https://[a-z0-9-]+\.supabase\.co", url
    ):
        raise ValueError("Invalid Supabase URL.")

    if not key.startswith("sb_secret_"):
        raise ValueError("Invalid Supabase secret key type.")

    if bucket != "fraud-reports":
        raise ValueError("Unexpected storage bucket.")

    object_path = f"users/{account_id}/{filename}"

    request = urllib.request.Request(
        f"{url}/storage/v1/object/{bucket}/{object_path}",
        headers={"apikey": key},
        method="GET",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:
            content = response.read(MAX_REPORT_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Cloud download failed (HTTP {exc.code})."
        ) from None

    if not content:
        raise ValueError("Downloaded report is empty.")

    if len(content) > MAX_REPORT_BYTES:
        raise ValueError(
            "Downloaded report exceeds the 20 MB limit."
        )

    # Exclusive creation prevents overwriting an existing report.
    with target.open("xb") as output:
        output.write(content)

    return {
        "downloaded": True,
        "filename": filename,
        "local_path": str(target),
        "size_bytes": len(content),
    }
