"""Delete account-owned Supabase reports with explicit confirmation."""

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


def delete_cloud_report(
    filename,
    active_reports=None,
    confirmed=False,
):
    """Delete one non-active report belonging to the signed-in account."""

    account_id = _authenticated_account_id()

    if confirmed is not True:
        raise PermissionError(
            "Explicit deletion confirmation is required."
        )

    if not isinstance(filename, str):
        raise ValueError("Invalid report filename.")

    if FILENAME_PATTERN.fullmatch(filename) is None:
        raise ValueError("Invalid generated report filename.")

    project_dir = Path(__file__).resolve().parent.parent
    account_dir = (
        project_dir / "Reports" / "users" / account_id
    ).resolve()

    local_report_path = (account_dir / filename).resolve()

    protected_paths = {
        str(Path(path).resolve())
        for path in (active_reports or [])
    }

    if str(local_report_path) in protected_paths:
        raise PermissionError(
            "An active report cannot be deleted."
        )

    inventory = list_cloud_reports()

    if filename not in inventory["Filename"].values:
        raise FileNotFoundError(
            "Report was not found in your cloud account."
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
        method="DELETE",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=30
        ) as response:
            if response.status not in (200, 204):
                raise RuntimeError(
                    "Supabase did not confirm deletion."
                )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Cloud deletion failed (HTTP {exc.code})."
        ) from None

    return {
        "deleted": True,
        "filename": filename,
        "object_path": object_path,
    }
