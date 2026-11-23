"""Secure server-side upload of account-owned CSV reports."""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

from src.cloud_report_manager import (
    FILENAME_PATTERN,
    _authenticated_account_id,
)

MAX_REPORT_BYTES = 20 * 1024 * 1024


def upload_cloud_report(report_path):
    """Upload an authenticated user's generated CSV report."""

    account_id = _authenticated_account_id()

    project_dir = Path(__file__).resolve().parent.parent
    allowed_dir = (
        project_dir / "Reports" / "users" / account_id
    ).resolve()

    source = Path(report_path)

    if source.is_symlink():
        raise ValueError("Symbolic links are not permitted.")

    source = source.resolve()

    if source.parent != allowed_dir:
        raise PermissionError(
            "Report is outside your account directory."
        )

    if not FILENAME_PATTERN.fullmatch(source.name):
        raise ValueError("Invalid generated report filename.")

    if not source.is_file():
        raise FileNotFoundError("Report file not found.")

    size = source.stat().st_size

    if size == 0:
        raise ValueError("Cannot upload an empty report.")

    if size > MAX_REPORT_BYTES:
        raise ValueError(
            "Report exceeds the 20 MB cloud upload limit."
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
        raise ValueError("Invalid Supabase secret key.")

    if bucket != "fraud-reports":
        raise ValueError("Unexpected storage bucket.")

    object_path = f"users/{account_id}/{source.name}"

    with source.open("rb") as report:
        content = report.read()

    if len(content) != size:
        raise RuntimeError("Report changed during preparation.")

    request = urllib.request.Request(
        f"{url}/storage/v1/object/{bucket}/{object_path}",
        data=content,
        headers={
            "apikey": key,
            "Content-Type": "text/csv",
            "x-upsert": "false",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Cloud upload failed (HTTP {error.code})."
        ) from None

    return {
        "uploaded": True,
        "filename": source.name,
        "object_path": object_path,
        "size_bytes": size,
        "response": result,
    }
