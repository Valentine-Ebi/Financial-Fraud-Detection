
"""Private Supabase report inventory for authenticated Streamlit users."""

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from hashlib import sha256

import pandas as pd
import streamlit as st


FILENAME_PATTERN = re.compile(
    r"(?:fraud_predictions|investigation)_[0-9a-f]{12}\.csv"
)

ACCOUNT_PATTERN = re.compile(r"[0-9a-f]{64}")

COLUMNS = [
    "Filename",
    "Report Type",
    "Size (MB)",
    "Created/Modified",
    "Path",
]


def _authenticated_account_id():
    """Derive the storage identity from trusted Streamlit OAuth state."""

    if not st.user.is_logged_in:
        raise PermissionError("Google authentication is required.")

    email = str(st.user.get("email", "")).strip().lower()
    subject = str(st.user.get("sub", "")).strip()
    verified = st.user.get("email_verified", False)

    # Allow any authenticated Google account with a verified email.
    if not email:
        raise PermissionError("Google account email is missing.")

    if verified not in (True, "true", "True"):
        raise PermissionError("Google email is not verified.")

    if not subject:
        raise PermissionError("Google account identity is missing.")

    # Create a unique storage identifier for each Google account.
    account_id = sha256(subject.encode("utf-8")).hexdigest()

    if not ACCOUNT_PATTERN.fullmatch(account_id):
        raise ValueError("Invalid account identifier.")

    return account_id


def list_cloud_reports():
    """List current user's private CSV reports; never read file content."""

    account_id = _authenticated_account_id()

    config = st.secrets["supabase"]
    url = str(config["url"]).strip().rstrip("/")
    key = str(config["secret_key"]).strip()
    bucket = str(config["bucket"]).strip()

    if not re.fullmatch(
        r"https://[a-z0-9-]+\.supabase\.co", url
    ):
        raise ValueError("Invalid Supabase project URL.")

    if not key.startswith("sb_secret_"):
        raise ValueError("Invalid Supabase secret key type.")

    if bucket != "fraud-reports":
        raise ValueError("Unexpected Supabase bucket.")

    prefix = f"users/{account_id}/"
    records = []
    offset = 0
    limit = 100

    while True:
        payload = json.dumps({
            "prefix": prefix,
            "limit": limit,
            "offset": offset,
            "sortBy": {
                "column": "created_at",
                "order": "desc",
            },
        }).encode("utf-8")

        request = urllib.request.Request(
            f"{url}/storage/v1/object/list/{bucket}",
            data=payload,
            headers={
                "apikey": key,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=20
            ) as response:
                items = json.load(response)

        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Supabase report listing failed (HTTP {exc.code})."
            ) from None

        if not isinstance(items, list):
            raise RuntimeError("Unexpected Supabase listing response.")

        for item in items:
            filename = item.get("name", "")

            if not FILENAME_PATTERN.fullmatch(filename):
                continue

            metadata = item.get("metadata") or {}
            size = int(metadata.get("size") or 0)

            modified = (
                item.get("updated_at")
                or item.get("created_at")
                or ""
            )

            try:
                timestamp = datetime.fromisoformat(
                    modified.replace("Z", "+00:00")
                ).astimezone(timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )

            except (ValueError, TypeError):
                timestamp = ""

            report_type = (
                "Prediction"
                if filename.startswith("fraud_predictions_")
                else "Investigation"
            )

            records.append({
                "Filename": filename,
                "Report Type": report_type,
                "Size (MB)": round(size / (1024 ** 2), 2),
                "Created/Modified": timestamp,
                "Path": prefix + filename,
            })

        if len(items) < limit:
            break

        offset += limit

    return pd.DataFrame(records, columns=COLUMNS)
