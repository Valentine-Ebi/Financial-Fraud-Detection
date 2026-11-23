
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import altair as alt
import pandas as pd
import streamlit as st

from src.batch_predict import process_large_csv
from src.investigation import filter_prediction_report
from src.report_manager import list_generated_reports, delete_generated_report
from src.predict import load_model_bundle


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI-Powered Financial Fraud Detection & Monitoring System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# FRAUD_INTELLIGENCE_AUTH_GATE_V1
# GOOGLE AUTHENTICATION AND ACCESS CONTROL
# ==================================================

if not st.user.is_logged_in:
    st.title("Fraud Intelligence")
    st.subheader("Secure Google Sign-In")

    st.info(
        "Sign in with an approved Google account "
        "to access the fraud detection system."
    )

    if st.button(
        "Sign in with Google",
        type="primary",
        key="fraud_google_login",
    ):
        st.login()

    st.stop()


# Check the approved-user allowlist.
try:
    allowed_emails = {
        str(email).strip().lower()
        for email in st.secrets["access"]["allowed_emails"]
        if str(email).strip()
    }
except (KeyError, TypeError, AttributeError):
    st.error("Access control configuration is unavailable.")
    st.stop()

current_email = str(
    st.user.get("email", "")
).strip().lower()

email_verified = st.user.get("email_verified") is True

if (
    not allowed_emails
    or not current_email
    or not email_verified
    or current_email not in allowed_emails
):
    st.error(
        "Access denied. This Google account is "
        "not authorized to use Fraud Intelligence."
    )

    if st.button(
        "Sign out",
        key="fraud_unauthorized_logout",
    ):
        st.logout()

    st.stop()


# Authorized users continue to the dashboard.
# Account controls are rendered after the main navigation.

# END FRAUD_INTELLIGENCE_AUTH_GATE_V1



# ==================================================

# FRAUD_TOP_GAP_FIX_V1
# Hide empty CSS-only Streamlit layout wrappers.

st.html("""
<style>
@media (min-width: 769px) {

    /* Remove empty Streamlit elements before page content */
    [data-testid="stMainBlockContainer"]
    [data-testid="stElementContainer"]:has(> style):not(:has(p, h1, h2, h3, button, input)) {
        display: none !important;
    }

    /* Keep the main content close to the header */
    [data-testid="stMainBlockContainer"],
    .stMain .block-container {
        padding-top: 0.25rem !important;
    }

    /* Remove spacing created by empty vertical blocks */
    [data-testid="stMainBlockContainer"]
    [data-testid="stVerticalBlock"] > div:empty {
        display: none !important;
    }
}
</style>
""")

# END FRAUD_TOP_GAP_FIX_V1


# ==================================================
# FRAUD_DESKTOP_MOBILE_HEADER_FIX_V1
# Remove mobile header layout space on desktop only.
# ==================================================

st.html("""
<style>
@media (min-width: 769px) {

    /* Hide the entire Streamlit wrapper containing the mobile header. */
    [data-testid="stElementContainer"]:has(.mobile-context-main) {
        display: none !important;
    }

}
</style>
""")

# END FRAUD_DESKTOP_MOBILE_HEADER_FIX_V1


# FRAUD_MAIN_TOP_SPACING_V1
# Compact desktop content spacing
# ==================================================

st.html(
    """
    <style>
    @media (min-width: 769px) {
        [data-testid="stMainBlockContainer"] {
            padding-top: 0.25rem !important;
        }

        .stMain .block-container {
            padding-top: 0.25rem !important;
        }

        [data-testid="stMainBlockContainer"] > div:first-child {
            margin-top: 0 !important;
        }
    }
    </style>
    """,
)

# END FRAUD_MAIN_TOP_SPACING_V1


# ACCOUNT_SPECIFIC_REPORT_STORAGE_V1
from hashlib import sha256

PROJECT_DIR = Path(__file__).resolve().parent
REPORT_ROOT = PROJECT_DIR / "Reports"

# Google 'sub' is a stable identity identifier for this OAuth user.
google_subject = str(st.user.get("sub", "")).strip()

if not google_subject:
    st.error(
        "Google account identifier is unavailable. "
        "Report access has been blocked for security."
    )
    st.stop()

account_id = sha256(
    google_subject.encode("utf-8")
).hexdigest()

REPORT_DIR = REPORT_ROOT / "users" / account_id

# Clear report state if the authenticated identity changes.
if st.session_state.get("_fraud_report_account") != account_id:
    for state_key in (
        "batch_results",
        "investigation_results",
        "selected_saved_prediction_report",
        "report_to_delete",
        "_saved_report_loaded_notice",
    ):
        st.session_state.pop(state_key, None)

    st.session_state["_fraud_report_account"] = account_id

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# END ACCOUNT_SPECIFIC_REPORT_STORAGE_V1





REQUIRED_COLUMNS = [
    "step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"
]


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def get_model():
    return load_model_bundle()


def reset_results():
    st.session_state.pop("batch_results", None)
    st.session_state.pop("investigation_results", None)


try:
    model_bundle = get_model()
except Exception as error:
    st.error("Unable to load the XGBoost fraud detection model.")
    st.exception(error)
    st.stop()


# ==================================================
# DASHBOARD STYLING
# ==================================================

st.html(
    """
<style>

/* ==========================================
   MOBILE READABILITY AND RESPONSIVENESS
   ========================================== */

/* Ensure KPI cards have readable text */
div[data-testid="stMetric"] {
    color: #123B68 !important;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #123B68 !important;
}

/* Mobile-specific improvements */
@media (max-width: 768px) {

    /* Main page spacing */
    .block-container {
        padding: 0.75rem 1rem 2rem 1rem;
        max-width: 100%;
    }

    /* Smaller banner */
    .dashboard-header {
        padding: 1.1rem 1rem;
        margin-bottom: 0.8rem;
        border-radius: 12px;
    }

    .dashboard-header h1 {
        font-size: 1.45rem;
        line-height: 1.3;
        overflow-wrap: break-word;
    }

    .dashboard-header p {
        font-size: 0.88rem;
        line-height: 1.5;
    }

    .dashboard-eyebrow {
        font-size: 0.65rem;
    }

    /* Compact section headings */
    div[data-testid="stHeadingWithActionElements"]:has(h2),
    div[data-testid="stHeadingWithActionElements"]:has(h3) {
        padding: 0.5rem 0.75rem;
        margin-top: 0.4rem;
        margin-bottom: 0.5rem;
        border-radius: 7px;
    }

    div[data-testid="stHeadingWithActionElements"]:has(h2) h2 {
        font-size: 1.4rem;
        line-height: 1.3;
    }

    div[data-testid="stHeadingWithActionElements"]:has(h3) h3 {
        font-size: 1.2rem;
        line-height: 1.3;
    }

    /* Compact KPI cards */
    div[data-testid="stMetric"] {
        padding: 0.85rem 1rem;
        border-radius: 10px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }

    /* Improve table usability */
    div[data-testid="stDataFrame"] {
        max-width: 100%;
        overflow-x: auto;
    }
}

/* Main layout */
.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1500px;
    border-left: 1px solid rgba(148,163,184,0.20);
    border-right: 1px solid rgba(148,163,184,0.20);
}

h1, h2, h3 {
    letter-spacing: -0.025em;
}

/* Header */
.dashboard-header {
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    border-radius: 16px;
    background: linear-gradient(120deg, #0B1730, #142D52);
}

.dashboard-header h1 {
    color: #FFFFFF;
    font-size: clamp(1.5rem, 3vw, 2.3rem);
    font-weight: 750;
    margin: 0 0 0.6rem 0;
}

.dashboard-header p {
    color: #CBD5E1;
    font-size: 0.96rem;
    margin: 0;
}

.dashboard-eyebrow {
    color: #7DD3FC;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    margin-bottom: 0.7rem;
}

/* KPI cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #E7F0FC, #D9E8FA);
    border: 1px solid #BBD3F1;
    border-left: 4px solid #174574;
    border-radius: 12px;
    padding: 1.25rem;
    box-shadow: 0 3px 10px rgba(15,35,65,0.06);
}

div[data-testid="stMetricLabel"] p {
    color: #315A86;
    font-size: 0.88rem;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #123B68;
    font-size: 1.9rem;
    font-weight: 750;
}

/* Section headings */
div[data-testid="stHeadingWithActionElements"]:has(h2),
div[data-testid="stHeadingWithActionElements"]:has(h3) {
    background: #E8EFF8;
    border-left: 4px solid #174574;
    border-radius: 8px;
    padding: 0.65rem 1rem;
    margin-top: 0.75rem;
    margin-bottom: 0.8rem;
}

div[data-testid="stHeadingWithActionElements"]:has(h2) h2,
div[data-testid="stHeadingWithActionElements"]:has(h3) h3 {
    color: #173B63;
    font-weight: 700;
}

/* Uploads and tables */
div[data-testid="stFileUploader"],
div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1730, #142B49);
    border-right: 1px solid #243C5B;
}

section[data-testid="stSidebar"] .stSidebarUserContent {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #CBD5E1;
}

/* Sidebar branding */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 2.2rem;
}

.sidebar-brand-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    background: #1D456C;
    color: #7DD3FC;
    width: 44px;
    height: 44px;
    border-radius: 12px;
    font-size: 1.5rem;
}

.sidebar-brand-title {
    color: #FFFFFF;
    font-size: 1.08rem;
    font-weight: 750;
}

.sidebar-brand-subtitle {
    color: #94A3B8;
    font-size: 0.65rem;
    font-weight: 650;
    letter-spacing: 0.08em;
    margin-top: 3px;
}

.sidebar-label {
    color: #94A3B8;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    margin-bottom: 0.8rem;
}

/* Sidebar navigation */
section[data-testid="stSidebar"]
div[role="radiogroup"] label {
    box-sizing: border-box;
    display: flex;
    align-items: center;
    width: 100%;
    min-height: 44px;
    padding: 0.65rem 0.85rem;
    border-radius: 9px;
    margin-bottom: 0.35rem;
    transition: background 0.2s ease;
}

section[data-testid="stSidebar"]
div[role="radiogroup"] label:hover {
    background: #1C3656;
}

section[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input:checked) {
    background: #254A75;
    border-left: 3px solid #7DD3FC;
}

section[data-testid="stSidebar"]
div[role="radiogroup"] label p {
    color: #E2E8F0;
    font-weight: 500;
}

section[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF;
    font-weight: 700;
}

/* Hide native radio circles but keep navigation functional */
section[data-testid="stSidebar"]
div[role="radiogroup"]
label:has(input[type="radio"]) > div:first-child {
    display: none !important;
}

section[data-testid="stSidebar"]
div[role="radiogroup"] input[type="radio"] {
    position: absolute;
    opacity: 0;
}

/* Sidebar status */
.sidebar-status {
    background: #153A35;
    border: 1px solid #285B50;
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
}

.sidebar-status-title {
    color: #86EFAC;
    font-size: 0.9rem;
    font-weight: 750;
    margin-bottom: 0.7rem;
}

.sidebar-status-detail {
    color: #CBD5E1;
    font-size: 0.78rem;
    margin-top: 0.35rem;
}

section[data-testid="stSidebar"] hr {
    border-color: #31445E;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
        border: none;
    }

    .dashboard-header {
        padding: 1.3rem 1rem;
    }

    div[data-testid="stMetric"] {
        padding: 1rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
    }
}


/* MOBILE_BOTTOM_NAV_V1 */

.st-key-mobile_bottom_navigation {
    display: none;
}

@media (max-width: 768px) {

    .block-container {
        padding-bottom: 7rem !important;
    }

    .st-key-mobile_bottom_navigation {
        display: block !important;
        position: fixed !important;
        bottom: 0;
        left: 0;
        right: 0;
        z-index: 999999;
        background: #FFFFFF;
        border-top: 1px solid #DCE4EE;
        box-shadow: 0 -4px 16px rgba(0,0,0,0.12);
        padding: 0.4rem 0.2rem;
        padding-bottom: max(0.4rem, env(safe-area-inset-bottom));
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        justify-content: space-around !important;
        gap: 0 !important;
        width: 100%;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] label {
        flex: 1 1 0 !important;
        min-width: 0 !important;
        text-align: center;
        padding: 0.45rem 0.05rem !important;
        margin: 0 !important;
        border-radius: 8px;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        color: #64748B;
        cursor: pointer;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label > div:first-child {
        display: none !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] label p {
        font-size: 0.68rem !important;
        white-space: nowrap !important;
        color: inherit !important;
        margin: 0 !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label::before {
        content: "";
        display: block;
        width: 20px;
        height: 20px;
        margin-bottom: 0.25rem;
        background: currentColor;
        -webkit-mask-size: contain;
        mask-size: contain;
        -webkit-mask-position: center;
        mask-position: center;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:has(input:checked) {
        background: #E8EFF8 !important;
        color: #174574 !important;
        font-weight: 700 !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:has(input:checked) p {
        color: #174574 !important;
        font-weight: 700 !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:nth-child(1)::before {
        content: "⌂";
        background: none;
        font-size: 1.5rem;
        line-height: 20px;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:nth-child(2)::before {
        content: "◆";
        background: none;
        font-size: 1.2rem;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:nth-child(3)::before {
        content: "▥";
        background: none;
        font-size: 1.3rem;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:nth-child(4)::before {
        content: "⌕";
        background: none;
        font-size: 1.5rem;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"]
    label:nth-child(5)::before {
        content: "▤";
        background: none;
        font-size: 1.3rem;
    }
}


/* MOBILE_NAV_LAYOUT_FIX_V2 */

@media (max-width: 768px) {

    .st-key-mobile_bottom_navigation {
        padding: 0.3rem 0.15rem !important;
        padding-bottom: max(
            0.3rem,
            env(safe-area-inset-bottom)
        ) !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] {
        display: grid !important;
        grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
        gap: 0 !important;
        width: 100% !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label {
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        padding: 0.4rem 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label div {
        min-width: 0 !important;
        max-width: 100% !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label p {
        font-size: clamp(
            0.48rem,
            2.2vw,
            0.63rem
        ) !important;
        letter-spacing: -0.025em !important;
        text-align: center !important;
        white-space: nowrap !important;
        max-width: 100% !important;
        overflow: hidden !important;
        margin: 0 !important;
    }

    .block-container {
        padding-bottom: 7rem !important;
    }
}


/* MOBILE_NAV_FIX_V3 */
@media (max-width: 768px) {

    .st-key-mobile_bottom_navigation [role="radiogroup"] {
        display: grid !important;
        grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
        width: 100% !important;
        gap: 0 !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] label {
        min-width: 0 !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        padding: 0.45rem 0.05rem !important;
        overflow: hidden !important;
    }

    .st-key-mobile_bottom_navigation [role="radiogroup"] label p {
        font-size: 10px !important;
        text-align: center !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        width: 100% !important;
        margin: 0 !important;
    }
}


/* MOBILE_NAV_POLISH_V4 */

@media (max-width: 768px) {

    .st-key-mobile_bottom_navigation {
        left: 0 !important;
        right: 0 !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        padding: 0.35rem 0.3rem !important;
        padding-bottom: max(
            0.35rem,
            env(safe-area-inset-bottom)
        ) !important;
    }

    .st-key-mobile_bottom_navigation
    [data-testid="stVerticalBlock"],
    .st-key-mobile_bottom_navigation
    [data-testid="stElementContainer"],
    .st-key-mobile_bottom_navigation
    [data-testid="stRadio"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] {
        display: grid !important;
        grid-template-columns:
            repeat(5, minmax(0, 1fr)) !important;
        width: 100% !important;
        max-width: 100% !important;
        justify-content: stretch !important;
        align-items: stretch !important;
        gap: 2px !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        min-height: 80px !important;
        box-sizing: border-box !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        padding: 0.5rem 0.1rem !important;
        margin: 0 !important;
        border-radius: 12px !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label::before {
        margin: 0 auto 0.4rem auto !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label p {
        width: 100% !important;
        max-width: 100% !important;
        text-align: center !important;
        font-size: 11px !important;
        line-height: 1.25 !important;
        white-space: nowrap !important;
        margin: 0 !important;
    }

    .block-container {
        padding-bottom: 8rem !important;
    }
}


/* MOBILE_FINAL_VISUAL_FIX_V5 */

@media (max-width: 768px) {

    /* 1. Hide the old Streamlit sidebar on phones */

    /* Old mobile sidebar hiding rules removed. */

    /* 2. Correct the dashboard banner */

    .dashboard-header {
        padding-top: 2rem !important;
        padding-bottom: 1.5rem !important;
        margin-top: 0.5rem !important;
        overflow: visible !important;
    }

    .dashboard-eyebrow {
        display: block !important;
        position: static !important;
        margin-top: 0 !important;
        margin-bottom: 0.8rem !important;
        padding-top: 0.3rem !important;
        transform: none !important;
        line-height: 1.5 !important;
        font-size: 0.7rem !important;
        letter-spacing: 0.12em !important;
        overflow-wrap: break-word !important;
    }

    .dashboard-header h1 {
        margin-top: 0 !important;
        font-size: 1.4rem !important;
        line-height: 1.35 !important;
    }

    /* 3. Enlarge and centre bottom navigation icons */

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label::before {
        display: block !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        font-size: 32px !important;
        line-height: 36px !important;
        text-align: center !important;
        margin: 0 auto 0.35rem auto !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label {
        min-height: 88px !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label p {
        font-size: 11px !important;
        line-height: 1.3 !important;
        text-align: center !important;
    }

    /* Keep dashboard content above fixed bottom bar */

    .block-container {
        padding-bottom: 9rem !important;
    }
}


/* STANDARD_MOBILE_ICONS_V7 */

@media (max-width: 768px) {

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label::before {
        content: "" !important;
        display: block !important;
        width: 38px !important;
        height: 38px !important;
        min-width: 38px !important;
        flex-shrink: 0 !important;
        font-size: 0 !important;
        line-height: 0 !important;
        background-color: currentColor !important;
        background-image: none !important;
        -webkit-mask-repeat: no-repeat !important;
        mask-repeat: no-repeat !important;
        -webkit-mask-position: center !important;
        mask-position: center !important;
        -webkit-mask-size: 31px 31px !important;
        mask-size: 31px 31px !important;
        margin: 0 auto 0.4rem auto !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label:nth-child(1)::before {
        content: "" !important;
        background-color: currentColor !important;
        -webkit-mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0ibTMgOSA5LTcgOSA3djExYTEgMSAwIDAgMS0xIDFINGExIDEgMCAwIDEtMS0xVjlaIi8+CiAgICA8cGF0aCBkPSJNOSAyMXYtOWg2djkiLz4KICAgIDwvc3ZnPg==") !important;
        mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0ibTMgOSA5LTcgOSA3djExYTEgMSAwIDAgMS0xIDFINGExIDEgMCAwIDEtMS0xVjlaIi8+CiAgICA8cGF0aCBkPSJNOSAyMXYtOWg2djkiLz4KICAgIDwvc3ZnPg==") !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label:nth-child(2)::before {
        content: "" !important;
        background-color: currentColor !important;
        -webkit-mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTEyIDIyczgtNCA4LTEwVjVsLTgtMy04IDN2N2MwIDYgOCAxMCA4IDEwWiIvPgogICAgPHBhdGggZD0ibTkgMTIgMiAyIDQtNCIvPgogICAgPC9zdmc+") !important;
        mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTEyIDIyczgtNCA4LTEwVjVsLTgtMy04IDN2N2MwIDYgOCAxMCA4IDEwWiIvPgogICAgPHBhdGggZD0ibTkgMTIgMiAyIDQtNCIvPgogICAgPC9zdmc+") !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label:nth-child(3)::before {
        content: "" !important;
        background-color: currentColor !important;
        -webkit-mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTMgM3YxOCIvPgogICAgPHBhdGggZD0iTTggMTJ2OSIvPgogICAgPHBhdGggZD0iTTEzIDd2MTQiLz4KICAgIDxwYXRoIGQ9Ik0xOCAzdjE4Ii8+CiAgICA8cGF0aCBkPSJNMjMgMTZ2NSIvPgogICAgPC9zdmc+") !important;
        mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTMgM3YxOCIvPgogICAgPHBhdGggZD0iTTggMTJ2OSIvPgogICAgPHBhdGggZD0iTTEzIDd2MTQiLz4KICAgIDxwYXRoIGQ9Ik0xOCAzdjE4Ii8+CiAgICA8cGF0aCBkPSJNMjMgMTZ2NSIvPgogICAgPC9zdmc+") !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label:nth-child(4)::before {
        content: "" !important;
        background-color: currentColor !important;
        -webkit-mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPGNpcmNsZSBjeD0iMTEiIGN5PSIxMSIgcj0iOCIvPgogICAgPHBhdGggZD0ibTIxIDIxLTQuMzUtNC4zNSIvPgogICAgPC9zdmc+") !important;
        mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPGNpcmNsZSBjeD0iMTEiIGN5PSIxMSIgcj0iOCIvPgogICAgPHBhdGggZD0ibTIxIDIxLTQuMzUtNC4zNSIvPgogICAgPC9zdmc+") !important;
    }

    .st-key-mobile_bottom_navigation
    [role="radiogroup"] label:nth-child(5)::before {
        content: "" !important;
        background-color: currentColor !important;
        -webkit-mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTMgN2EyIDIgMCAwIDEgMi0yaDVsMiAyaDdhMiAyIDAgMCAxIDIgMnYxMGEyIDIgMCAwIDEtMiAySDVhMiAyIDAgMCAxLTItMloiLz4KICAgIDxwYXRoIGQ9Ik0zIDExaDE4Ii8+CiAgICA8L3N2Zz4=") !important;
        mask-image: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPgogICAgPHBhdGggZD0iTTMgN2EyIDIgMCAwIDEgMi0yaDVsMiAyaDdhMiAyIDAgMCAxIDIgMnYxMGEyIDIgMCAwIDEtMiAySDVhMiAyIDAgMCAxLTItMloiLz4KICAgIDxwYXRoIGQ9Ik0zIDExaDE4Ii8+CiAgICA8L3N2Zz4=") !important;
    }

}


/* MOBILE_HEADER_CLEANUP_V9 */

@media (max-width: 768px) {

    /* Hide Streamlit's original top toolbar and sidebar toggle */

    /* Old mobile header hiding rules removed. */

    /* Keep the old sidebar hidden on phones */

    /* Old mobile sidebar hiding rule removed. */

    /* Reduce unused space at the top of the page */

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 0.75rem !important;
        padding-bottom: 9rem !important;
    }

    /* Remove unnecessary space around page headings */

    div[data-testid="stHeadingWithActionElements"]:has(h1),
    div[data-testid="stHeadingWithActionElements"]:has(h2) {
        margin-top: 0 !important;
    }

    /* Keep the Home banner compact */

    .dashboard-header {
        margin-top: 0 !important;
        margin-bottom: 1rem !important;
    }

    /* Prevent mobile content being covered by bottom navigation */

    .st-key-mobile_bottom_navigation {
        z-index: 999999 !important;
    }
}


/* MOBILE_PAGE_SPACING_V10 */

@media (max-width: 768px) {

    /* Remove reserved space from Streamlit's hidden header */
    header[data-testid="stHeader"] {
        display: none !important;
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* Bring content closer to the top */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    /* Remove layout space reserved by the fixed navigation */
    div[data-testid="stElementContainer"]:
    has(.st-key-mobile_bottom_navigation) {
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* Keep page headings compact */
    div[data-testid="stHeadingWithActionElements"]:has(h1),
    div[data-testid="stHeadingWithActionElements"]:has(h2) {
        margin-top: 0 !important;
    }

    /* Preserve space for the mobile navigation */
    .block-container {
        padding-bottom: 9rem !important;
    }
}


/* RESTORE_MOBILE_SIDEBAR_V11 */

@media (max-width: 768px) {

    /* Restore Streamlit's mobile header */

    header[data-testid="stHeader"] {
        display: flex !important;
        visibility: visible !important;
        height: 48px !important;
        min-height: 48px !important;
        max-height: 48px !important;
        padding: 0 !important;
        margin: 0 !important;
        background: #FFFFFF !important;
    }

    /* Restore the original collapsible sidebar */

    section[data-testid="stSidebar"] {
        display: block !important;
        visibility: visible !important;
    }

    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        display: flex !important;
        visibility: visible !important;
    }

    /* Make the sidebar opening button easy to tap */

    [data-testid="stSidebarCollapsedControl"] button,
    button[aria-label="Open sidebar"],
    button[aria-label="Expand sidebar"] {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 46px !important;
        height: 44px !important;
        min-width: 46px !important;
        padding: 8px !important;
        position: relative !important;
        cursor: pointer !important;
    }

    /* Replace the original double arrows with a hamburger */

    [data-testid="stSidebarCollapsedControl"] button svg,
    button[aria-label="Open sidebar"] svg,
    button[aria-label="Expand sidebar"] svg {
        opacity: 0 !important;
    }

    [data-testid="stSidebarCollapsedControl"] button::after,
    button[aria-label="Open sidebar"]::after,
    button[aria-label="Expand sidebar"]::after {
        content: "" !important;
        display: block !important;
        position: absolute !important;
        width: 27px !important;
        height: 22px !important;
        top: 50% !important;
        left: 50% !important;
        transform: translate(-50%, -50%) !important;
        background:
            linear-gradient(#174574, #174574)
                center top / 27px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center center / 27px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center bottom / 27px 3px no-repeat !important;
        border-radius: 2px !important;
        pointer-events: none !important;
    }

    /* Keep the desktop-style sidebar close control */

    section[data-testid="stSidebar"]
    [data-testid="stSidebarCollapseButton"] svg {
        opacity: 1 !important;
    }

    /* Reduce the top spacing beneath the mobile header */

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 0.25rem !important;
        margin-top: 0 !important;
        padding-bottom: 9rem !important;
    }

    /* Keep the bottom tabs fixed and accessible */

    .st-key-mobile_bottom_navigation {
        z-index: 9999 !important;
    }
}


/* MOBILE_SIDEBAR_CONFLICT_CLEANUP_V12 */

@media (max-width: 768px) {

    section[data-testid="stSidebar"]
    [data-testid="stSidebarHeader"] {
        display: flex !important;
        visibility: visible !important;
    }

    [data-testid="stSidebarCollapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
    }

    header[data-testid="stHeader"] {
        display: flex !important;
        visibility: visible !important;
    }
}


/* HAMBURGER_ICON_CORRECTION_V13 */

@media (max-width: 768px) {

    /* Position the existing native sidebar opening control */
    [data-testid="stSidebarCollapsedControl"] {
        position: relative !important;
        display: flex !important;
        visibility: visible !important;
        align-items: center !important;
        justify-content: center !important;
        width: 48px !important;
        height: 48px !important;
        cursor: pointer !important;
    }

    /* Hide the original >> icon */
    [data-testid="stSidebarCollapsedControl"] svg {
        opacity: 0 !important;
    }

    [data-testid="stSidebarCollapsedControl"] button {
        font-size: 0 !important;
        color: transparent !important;
        width: 48px !important;
        height: 48px !important;
    }

    /* Draw three horizontal lines over the existing control */
    [data-testid="stSidebarCollapsedControl"]::after {
        content: "" !important;
        position: absolute !important;
        display: block !important;
        width: 26px !important;
        height: 22px !important;
        top: 50% !important;
        left: 50% !important;
        transform: translate(-50%, -50%) !important;
        background:
            linear-gradient(#174574, #174574)
                center top / 26px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center center / 26px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center bottom / 26px 3px no-repeat !important;
        pointer-events: none !important;
        z-index: 10 !important;
    }
}


/* HAMBURGER_EXACT_BUTTON_V14 */

@media (max-width: 768px) {

    /* Target the button identified in Chrome Developer Tools */

    button[data-testid="stExpandSidebarButton"] {
        display: flex !important;
        visibility: visible !important;
        align-items: center !important;
        justify-content: center !important;
        position: relative !important;
        width: 48px !important;
        height: 48px !important;
        min-width: 48px !important;
        cursor: pointer !important;
    }

    /* Hide Streamlit's keyboard_double_arrow_right icon */

    button[data-testid="stExpandSidebarButton"]
    span[data-testid="stIconMaterial"] {
        visibility: hidden !important;
    }

    /* Draw three horizontal lines on the real button */

    button[data-testid="stExpandSidebarButton"]::after {
        content: "" !important;
        display: block !important;
        position: absolute !important;
        width: 28px !important;
        height: 24px !important;
        left: 50% !important;
        top: 50% !important;
        transform: translate(-50%, -50%) !important;
        background:
            linear-gradient(#174574, #174574)
                center top / 28px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center center / 28px 3px no-repeat,
            linear-gradient(#174574, #174574)
                center bottom / 28px 3px no-repeat !important;
        pointer-events: none !important;
    }
}


/* MOBILE_CONTEXT_HEADER_V15 */

/* Hidden on laptops and desktop monitors */
.mobile-context-header {
    display: none;
}

@media (max-width: 768px) {

    .mobile-context-header {
        display: block !important;
        background: #FFFFFF;
        border: 1px solid #E0E8F1;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(18, 43, 73, 0.04);
        padding: 0.85rem 1rem;
        margin-top: 0 !important;
        margin-bottom: 0.5rem !important;
    }

    .mobile-context-main {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
    }

    .mobile-context-title {
        color: #123B68;
        font-size: 1rem;
        font-weight: 750;
        line-height: 1.3;
    }

    .mobile-context-subtitle {
        color: #718096;
        font-size: 0.62rem;
        font-weight: 650;
        letter-spacing: 0.08em;
        margin-top: 0.2rem;
    }

    .mobile-context-status {
        display: flex;
        align-items: center;
        gap: 0.35rem;
        color: #16804C;
        font-size: 0.7rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .mobile-status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22C55E;
        flex-shrink: 0;
    }

    .mobile-context-bottom {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-top: 1px solid #E8EEF5;
        margin-top: 0.75rem;
        padding-top: 0.65rem;
        color: #64748B;
        font-size: 0.77rem;
    }

    .mobile-context-bottom strong {
        color: #174574;
        font-weight: 700;
    }
}

</style>
    """,
)


# ==================================================
# DASHBOARD HEADER
# ==================================================



# ==================================================
# SIDEBAR NAVIGATION

# MOBILE_BOTTOM_NAV_V1
NAV_PAGES = [
    "Overview",
    "Fraud Detection",
    "Fraud Analytics",
    "Transaction Investigation",
    "Report Management",
]

NAV_LABELS = {
    "Overview": "Home",
    "Fraud Detection": "Detect",
    "Fraud Analytics": "Charts",
    "Transaction Investigation": "Review",
    "Report Management": "Reports",
}

if "dashboard_navigation" not in st.session_state:
    st.session_state["dashboard_navigation"] = "Overview"

if "mobile_page_navigation" not in st.session_state:
    st.session_state["mobile_page_navigation"] = (
        st.session_state["dashboard_navigation"]
    )

def sync_mobile_navigation():
    st.session_state["mobile_page_navigation"] = (
        st.session_state["dashboard_navigation"]
    )

def sync_desktop_navigation():
    st.session_state["dashboard_navigation"] = (
        st.session_state["mobile_page_navigation"]
    )

# ==================================================

with st.sidebar:
    st.markdown(
        """<div class="sidebar-brand">
  <div class="sidebar-brand-icon">◆</div>
  <div>
    <div class="sidebar-brand-title">Fraud Intelligence</div>
    <div class="sidebar-brand-subtitle">FINANCIAL MONITORING</div>
  </div>
</div>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Fraud Detection",
            "Fraud Analytics",
            "Transaction Investigation",
            "Report Management",
        ],
        key="dashboard_navigation",
        on_change=sync_mobile_navigation,
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        f"""<div class="sidebar-status">
  <div class="sidebar-status-title">● Model Ready</div>
  <div class="sidebar-status-detail">
      Detection engine: XGBoost
  </div>
  <div class="sidebar-status-detail">
      Decision threshold: {model_bundle['threshold']:.2f}
  </div>
</div>""",
        unsafe_allow_html=True,
    )

    # COMPACT_AUTH_SIDEBAR_V2
    from html import escape as escape_html

    st.markdown(
        """
        <style>
        /* Reduce excessive top spacing */
        section[data-testid="stSidebar"]
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.75rem !important;
        }

        /* Clear, compact logout button */
        section[data-testid="stSidebar"]
        .st-key-fraud_authorized_logout button {
            background: #24476C !important;
            color: #FFFFFF !important;
            border: 1px solid #52749B !important;
            border-radius: 7px !important;
            min-height: 2.25rem !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"]
        .st-key-fraud_authorized_logout button:hover {
            background: #35608C !important;
            color: #FFFFFF !important;
            border-color: #86B5E0 !important;
        }

        /* COMPACT_SIDEBAR_SPACING_V3 */

        section[data-testid="stSidebar"]
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.25rem !important;
        }

        section[data-testid="stSidebar"] .sidebar-brand {
            margin-top: 0 !important;
            margin-bottom: 0.6rem !important;
        }

        section[data-testid="stSidebar"] .sidebar-status {
            margin-top: 0.35rem !important;
            margin-bottom: 0.35rem !important;
        }

        section[data-testid="stSidebar"] hr {
            margin-top: 0.35rem !important;
            margin-bottom: 0.35rem !important;
        }

</style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="
            margin-top: 0;
            margin-bottom: 4px;
            padding: 8px 10px;
            background: #172E4D;
            border: 1px solid #355575;
            border-radius: 8px;
        ">
            <div style="
                color: #AFC6E2;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
                margin-bottom: 4px;
            ">
                SIGNED-IN ACCOUNT
            </div>
            <div style="
                color: #FFFFFF;
                font-size: 12px;
                font-weight: 500;
                overflow-wrap: anywhere;
            ">
                {escape_html(current_email)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "Sign out",
        key="fraud_authorized_logout",
        use_container_width=True,
    ):
        st.logout()

    # END COMPACT_AUTH_SIDEBAR_V2







# MOBILE_BOTTOM_NAV_V1 - Mobile navigation
with st.container(key="mobile_bottom_navigation"):
    st.radio(
        "Mobile Navigation",
        NAV_PAGES,
        format_func=lambda name: NAV_LABELS[name],
        horizontal=True,
        label_visibility="collapsed",
        key="mobile_page_navigation",
        on_change=sync_desktop_navigation,
    )


# FRAUD_COMPACT_HEADER_V1
st.html(
    """
    <style>
    @media (min-width: 769px) {

        /* Reduce space occupied by the Streamlit toolbar */
        header[data-testid="stHeader"] {
            height: 2.5rem !important;
            min-height: 2.5rem !important;
        }

        /* Move the dashboard content closer to the toolbar */
        [data-testid="stAppViewContainer"]
        [data-testid="stMainBlockContainer"] {
            padding-top: 0.25rem !important;
            margin-top: 0 !important;
        }

        /* Cover alternative Streamlit main-container selectors */
        .stApp .stMain .block-container {
            padding-top: 0.25rem !important;
            margin-top: 0 !important;
        }

        /* Keep the toolbar controls accessible */
        header[data-testid="stHeader"] button {
            visibility: visible !important;
        }
    }
    </style>
    """,
)
# END FRAUD_COMPACT_HEADER_V1



# FRAUD_COMPACT_OVERVIEW_V1
st.html("""
<style>
@media (min-width: 769px) {

    /* Overview only: reduce the main banner height */
    .dashboard-header {
        height: auto !important;
        min-height: 0 !important;
        padding: 1rem 1.4rem !important;
        margin-top: 0 !important;
        margin-bottom: 0.65rem !important;
    }

    .dashboard-header h1 {
        font-size: clamp(1.35rem, 2vw, 1.9rem) !important;
        line-height: 1.25 !important;
        margin: 0.45rem 0 !important;
    }

    .dashboard-header .dashboard-eyebrow {
        margin: 0 !important;
        padding: 0 !important;
    }

    .dashboard-header p {
        margin: 0.45rem 0 0 !important;
        line-height: 1.4 !important;
    }

    /* Compact section headings on Overview */
    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    div[data-testid="stHeadingWithActionElements"]:has(h2),
    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    div[data-testid="stHeadingWithActionElements"]:has(h3) {
        padding: 0.45rem 0.8rem !important;
        min-height: 0 !important;
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
    }

    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    div[data-testid="stHeadingWithActionElements"] h2,
    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    div[data-testid="stHeadingWithActionElements"] h3 {
        line-height: 1.25 !important;
    }

    /* Reduce Overview KPI card heights */
    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    [data-testid="stMetric"] {
        height: auto !important;
        min-height: 82px !important;
        padding: 0.55rem 0.85rem !important;
    }

    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    [data-testid="stMetricLabel"] {
        margin-bottom: 0.2rem !important;
    }

    [data-testid="stMainBlockContainer"]:has(.dashboard-header)
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        line-height: 1.25 !important;
    }
}
</style>
""")
# END FRAUD_COMPACT_OVERVIEW_V1



# FRAUD_STREAMLIT_166_UI_FIX_V1
# Restore clean navigation styling in newer Streamlit versions.

st.html("""
<style>
@media (min-width: 769px) {

    /* Hide decorative circles, not the actual radio inputs. */
    section[data-testid="stSidebar"]
    .st-key-dashboard_navigation
    label[data-testid="stRadioOption"]
    > div > div:first-child {
        display: none !important;
    }

    /* Remove additional spacing left by the circles. */
    section[data-testid="stSidebar"]
    .st-key-dashboard_navigation
    label[data-testid="stRadioOption"]
    > div {
        gap: 0 !important;
    }

}

/* Hide automatic anchor-link icons beside section headings. */
[data-testid="stMain"]
[data-testid="stHeadingWithActionElements"] a {
    display: none !important;
}
</style>
""")

# END FRAUD_STREAMLIT_166_UI_FIX_V1


# SUPABASE_CONNECTION_TEST_V1
# Temporary read-only diagnostic for the authenticated backend.

if st.sidebar.button(
    "Test Supabase Storage",
    key="test_supabase_storage_v1",
):
    import re
    import urllib.request
    import urllib.error

    try:
        settings = st.secrets["supabase"]

        url = str(settings["url"]).strip().rstrip("/")
        key = str(settings["secret_key"]).strip()
        bucket = str(settings["bucket"]).strip()

        if not re.fullmatch(
            r"https://[a-z0-9-]+[.]supabase[.]co",
            url,
        ):
            raise ValueError("Invalid Supabase project URL.")

        if not key.startswith("sb_secret_"):
            raise ValueError("Expected a Supabase Secret API key.")

        if bucket != "fraud-reports":
            raise ValueError("Unexpected storage bucket.")

        request = urllib.request.Request(
            url + "/storage/v1/bucket/fraud-reports",
            headers={"apikey": key},
            method="GET",
        )

        with urllib.request.urlopen(
            request,
            timeout=15,
        ) as response:
            import json
            details = json.load(response)

        if (
            details.get("id") == bucket
            and details.get("public") is False
        ):
            st.sidebar.success(
                "Supabase connected. Private bucket verified."
            )
        else:
            st.sidebar.error(
                "Bucket configuration requires review."
            )

    except urllib.error.HTTPError as error:
        st.sidebar.error(
            f"Supabase connection failed (HTTP {error.code})."
        )
    except Exception:
        st.sidebar.error(
            "Storage connection test failed. Review configuration."
        )

# END SUPABASE_CONNECTION_TEST_V1

# SUPABASE_REPORT_LIST_TEST_V1
if st.sidebar.button(
    "Test Cloud Report Listing",
    key="test_cloud_report_listing_v1",
):
    try:
        from src.cloud_report_manager import list_cloud_reports

        with st.sidebar.status("Checking cloud reports..."):
            cloud_reports = list_cloud_reports()

        st.sidebar.success(
            "Supabase report listing successful."
        )

        st.sidebar.info(
            f"Reports in your cloud account: {len(cloud_reports)}"
        )

        if not cloud_reports.empty:
            st.sidebar.dataframe(
                cloud_reports[
                    ["Filename", "Report Type", "Size (MB)"]
                ],
                hide_index=True,
            )

    except Exception:
        st.sidebar.error(
            "Cloud report listing failed. "
            "Review the server logs for the cause."
        )
# END SUPABASE_REPORT_LIST_TEST_V1

# SUPABASE_UPLOAD_TEST_V1
if st.sidebar.button(
    "Test Synthetic Cloud Upload",
    key="test_synthetic_cloud_upload_v1",
):
    import csv
    from uuid import uuid4
    from src.cloud_report_upload import upload_cloud_report
    from src.cloud_report_manager import list_cloud_reports

    test_filename = f"investigation_{uuid4().hex[:12]}.csv"
    test_path = REPORT_DIR / test_filename

    try:
        with test_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(
                ["Transaction ID", "Amount", "Classification"]
            )
            for number in range(1, 6):
                writer.writerow(
                    [f"TEST-{number:03d}", number * 100, "Test"]
                )

        result = upload_cloud_report(test_path)

        if not result.get("uploaded"):
            raise RuntimeError("Upload not confirmed.")

        cloud_reports = list_cloud_reports()

        if test_filename not in cloud_reports["Filename"].values:
            st.sidebar.warning(
                "Upload was acknowledged, but the report "
                "was not found in the subsequent cloud listing."
            )
        else:
            st.sidebar.success(
                "Synthetic CSV uploaded and verified in Supabase."
            )
            st.sidebar.info(
                f"Cloud reports in this account: {len(cloud_reports)}"
            )

    except Exception:
        st.sidebar.error(
            "Synthetic upload test failed. "
            "Check the Streamlit server logs."
        )
    finally:
        if test_path.is_file() and not test_path.is_symlink():
            test_path.unlink()

# END SUPABASE_UPLOAD_TEST_V1

# SUPABASE_DOWNLOAD_TEST_V1
if st.sidebar.button(
    "Test Synthetic Cloud Download",
    key="test_synthetic_cloud_download_v1",
):
    import csv
    from src.cloud_report_manager import list_cloud_reports
    from src.cloud_report_download import download_cloud_report

    downloaded_path = None

    try:
        cloud_reports = list_cloud_reports()

        candidates = cloud_reports.loc[
            cloud_reports["Report Type"] == "Investigation",
            "Filename",
        ].tolist()

        if not candidates:
            st.sidebar.warning(
                "No investigation report is available for testing."
            )
        else:
            # Test the existing synthetic investigation report.
            # Never overwrite an existing local report.
            verified = False

            for filename in candidates:
                if (REPORT_DIR / filename).exists():
                    continue

                result = download_cloud_report(filename)
                downloaded_path = Path(result["local_path"])

                with downloaded_path.open(
                    "r", newline="", encoding="utf-8"
                ) as file:
                    rows = list(csv.reader(file))

                expected = [
                    ["Transaction ID", "Amount", "Classification"],
                    ["TEST-001", "100", "Test"],
                    ["TEST-002", "200", "Test"],
                    ["TEST-003", "300", "Test"],
                    ["TEST-004", "400", "Test"],
                    ["TEST-005", "500", "Test"],
                ]

                if rows == expected:
                    verified = True
                    st.sidebar.success(
                        "Cloud download successful. "
                        "All 5 synthetic transactions verified."
                    )
                    st.sidebar.info(
                        f"Downloaded size: {result['size_bytes']} bytes"
                    )
                    break

                downloaded_path.unlink()
                downloaded_path = None

            if not verified:
                st.sidebar.warning(
                    "The expected synthetic report was not found."
                )

    except Exception:
        st.sidebar.error(
            "Cloud download test failed. "
            "Review the Streamlit server logs."
        )

    finally:
        if (
            downloaded_path is not None
            and downloaded_path.is_file()
            and not downloaded_path.is_symlink()
        ):
            downloaded_path.unlink()

# END SUPABASE_DOWNLOAD_TEST_V1

# SUPABASE_DELETE_TEST_V1
with st.sidebar.form("synthetic_cloud_delete_form_v1"):
    st.caption("Synthetic Cloud Report Deletion Test")

    delete_test_confirmed = st.checkbox(
        "I confirm deletion of the verified synthetic test CSV only.",
        key="synthetic_cloud_delete_confirmation_v1",
    )

    delete_test_clicked = st.form_submit_button(
        "Delete Synthetic Cloud Test Report",
    )

if delete_test_clicked:
    import csv
    from src.cloud_report_manager import list_cloud_reports
    from src.cloud_report_download import download_cloud_report
    from src.cloud_report_delete import delete_cloud_report

    expected_rows = [
        ["Transaction ID", "Amount", "Classification"],
        ["TEST-001", "100", "Test"],
        ["TEST-002", "200", "Test"],
        ["TEST-003", "300", "Test"],
        ["TEST-004", "400", "Test"],
        ["TEST-005", "500", "Test"],
    ]

    found_filename = None

    try:
        if delete_test_confirmed is not True:
            raise PermissionError("Deletion confirmation required.")

        inventory = list_cloud_reports()

        candidates = inventory.loc[
            inventory["Report Type"] == "Investigation",
            "Filename",
        ].tolist()

        for filename in candidates:
            local_path = REPORT_DIR / filename

            # Never touch an existing local report.
            if local_path.exists() or local_path.is_symlink():
                continue

            downloaded_path = None

            try:
                result = download_cloud_report(filename)
                downloaded_path = Path(result["local_path"])

                with downloaded_path.open(
                    "r", newline="", encoding="utf-8"
                ) as file:
                    actual_rows = list(csv.reader(file))

                if actual_rows == expected_rows:
                    found_filename = filename
                    break

            finally:
                if (
                    downloaded_path is not None
                    and downloaded_path.is_file()
                    and not downloaded_path.is_symlink()
                ):
                    downloaded_path.unlink()

        if found_filename is None:
            st.sidebar.warning(
                "No matching synthetic test report found. "
                "Nothing was deleted."
            )
        else:
            active_paths = []

            for session_key in (
                "batch_results",
                "investigation_results",
            ):
                session_result = st.session_state.get(session_key)

                if isinstance(session_result, dict):
                    for field in ("output_path", "source_report"):
                        value = session_result.get(field)
                        if value:
                            active_paths.append(value)

            result = delete_cloud_report(
                filename=found_filename,
                active_reports=active_paths,
                confirmed=delete_test_confirmed,
            )

            remaining = list_cloud_reports()

            if found_filename in remaining["Filename"].values:
                st.sidebar.error(
                    "Deletion could not be verified in cloud storage."
                )
            else:
                st.sidebar.success(
                    "Synthetic cloud report deleted successfully."
                )
                st.sidebar.info(
                    f"Cloud reports remaining: {len(remaining)}"
                )

    except Exception as error:
        st.sidebar.error(
            "Synthetic cloud deletion test failed. "
            "The requested operation was not fully verified."
        )
        st.sidebar.caption(type(error).__name__)

# END SUPABASE_DELETE_TEST_V1

# SUPABASE_CROSS_ACCOUNT_TEST_V1
if st.sidebar.button(
    "Test Cross-Account Protection",
    key="test_cross_account_protection_v1",
):
    from src.cloud_report_manager import list_cloud_reports
    from src.cloud_report_download import download_cloud_report

    target_filename = "investigation_371da72c1718.csv"

    try:
        own_reports = list_cloud_reports()

        if target_filename in own_reports["Filename"].values:
            st.sidebar.warning(
                "This report belongs to the current account. "
                "Sign in with the other approved Google account."
            )
        else:
            try:
                download_cloud_report(target_filename)

            except PermissionError:
                st.sidebar.success(
                    "Cross-account protection passed. "
                    "Unauthorized report download blocked."
                )

            except Exception as error:
                st.sidebar.error(
                    "Cross-account test returned an unexpected error."
                )
                st.sidebar.caption(type(error).__name__)

            else:
                st.sidebar.error(
                    "SECURITY FAILURE: Unauthorized download succeeded."
                )

    except Exception as error:
        st.sidebar.error(
            "Unable to complete cross-account security test."
        )
        st.sidebar.caption(type(error).__name__)

# END SUPABASE_CROSS_ACCOUNT_TEST_V1











page = st.session_state["dashboard_navigation"]

# ==================================================
# FRAUD_NAVIGATION_SCROLL_RESET_V2
# Reset the main viewport when dashboard navigation changes.

import json as _fraud_json

_fraud_scroll_script = """
<script>
(() => {
    const currentPage = __CURRENT_PAGE__;

    function resetScroll() {
        const selectors = [
            '[data-testid="stMain"]',
            '[data-testid="stAppViewContainer"]',
            'section.main',
            'main'
        ];

        const elements = [
            document.scrollingElement,
            document.documentElement,
            document.body,
            ...selectors.map(s => document.querySelector(s))
        ];

        for (const el of elements) {
            if (!el) continue;
            try {
                el.scrollTo({top: 0, left: 0, behavior: 'instant'});
                el.scrollTop = 0;
            } catch (e) {
                el.scrollTop = 0;
            }
        }

        window.scrollTo(0, 0);
    }

    function scheduleReset() {
        resetScroll();
        [60, 150, 350, 700, 1100].forEach(delay => {
            setTimeout(resetScroll, delay);
        });
    }

    if (window.__fraudNavigationPage !== currentPage) {
        window.__fraudNavigationPage = currentPage;
        scheduleReset();
    }

    if (!window.__fraudNavigationScrollListener) {
        window.__fraudNavigationScrollListener = true;

        document.addEventListener('click', event => {
            const target = event.target;
            if (!(target instanceof Element)) return;

            const sidebarNav = target.closest(
                '[data-testid="stSidebar"] [role="radiogroup"]'
            );

            const mobileNav = target.closest(
                '.st-key-mobile_page_navigation'
            );

            if (sidebarNav || mobileNav) {
                scheduleReset();
            }
        }, true);
    }
})();
</script>
"""

st.html(
    _fraud_scroll_script.replace(
        "__CURRENT_PAGE__",
        _fraud_json.dumps(page),
    ),
    unsafe_allow_javascript=True,
)

# END FRAUD_NAVIGATION_SCROLL_RESET_V2



# MOBILE_CONTEXT_HEADER_V15

mobile_page_labels = {
    "Overview": "Home",
    "Fraud Detection": "Detect",
    "Fraud Analytics": "Charts",
    "Transaction Investigation": "Review",
    "Report Management": "Reports",
}

mobile_current_page = mobile_page_labels.get(page, "Home")

st.markdown(
    f"""
<div class="mobile-context-header">
    <div class="mobile-context-main">
        <div class="mobile-context-brand">
            <div class="mobile-context-title">
                Fraud Intelligence
            </div>
            <div class="mobile-context-subtitle">
                FINANCIAL MONITORING
            </div>
        </div>
        <div class="mobile-context-status">
            <span class="mobile-status-dot"></span>
            Model Ready
        </div>
    </div>
    <div class="mobile-context-bottom">
        <span>Current page</span>
        <strong>{mobile_current_page}</strong>
    </div>
</div>
    """,
    unsafe_allow_html=True,
)




# MOBILE_NAV_FIX_V3
# Listen for mobile navigation taps and reset page scrolling.
st.html(
    """
<script>
(function () {
    if (window.__fraudMobileNavScrollV3) {
        return;
    }

    window.__fraudMobileNavScrollV3 = true;

    function resetScroll() {
        try {
            window.scrollTo({top: 0, left: 0, behavior: "instant"});

            if (document.scrollingElement) {
                document.scrollingElement.scrollTop = 0;
            }

            document.querySelectorAll(
                '[data-testid="stAppViewContainer"],' +
                '[data-testid="stMain"],' +
                'section.main'
            ).forEach(function (element) {
                element.scrollTop = 0;
            });
        } catch (error) {
            console.debug("Scroll reset:", error);
        }
    }

    document.addEventListener("click", function (event) {
        var target = event.target;

        if (!(target instanceof Element)) {
            return;
        }

        var label = target.closest(
            ".st-key-mobile_bottom_navigation label"
        );

        if (!label) {
            return;
        }

        if (!window.matchMedia("(max-width: 768px)").matches) {
            return;
        }

        [0, 150, 400, 800, 1400, 2200].forEach(
            function (delay) {
                setTimeout(resetScroll, delay);
            }
        );
    }, true);
})();
</script>
    """,
    unsafe_allow_javascript=True,
)



# MOBILE_NAV_LAYOUT_FIX_V2 - Reset scroll when changing pages
if "_navigation_last_page" not in st.session_state:
    st.session_state["_navigation_last_page"] = page

elif st.session_state["_navigation_last_page"] != page:
    st.session_state["_navigation_last_page"] = page

    st.html(
        """
<script>
(function () {
    if (!window.matchMedia("(max-width: 768px)").matches) {
        return;
    }

    function scrollToTop() {
        window.scrollTo(0, 0);

        if (document.scrollingElement) {
            document.scrollingElement.scrollTop = 0;
        }

        const containers = document.querySelectorAll(
            '[data-testid="stAppViewContainer"], ' +
            '[data-testid="stMain"], ' +
            'section.main'
        );

        containers.forEach(function (element) {
            element.scrollTop = 0;
        });
    }

    requestAnimationFrame(scrollToTop);
    setTimeout(scrollToTop, 100);
    setTimeout(scrollToTop, 350);
    setTimeout(scrollToTop, 700);
})();
</script>
        """,
        unsafe_allow_javascript=True,
    )



# ==================================================
# SHARED SESSION RESULTS
# ==================================================

results = st.session_state.get("batch_results")

if results is not None and "transaction_type_summary" not in results:
    st.session_state.pop("batch_results", None)
    st.session_state.pop("investigation_results", None)
    results = None

    st.warning(
        "Previous results are outdated. Please run fraud detection again."
    )


# ==================================================
# PAGE 1 — OVERVIEW
# ==================================================

if page == "Overview":

    # OVERVIEW_ONLY_BANNER_V8
    st.markdown(
        """
    <div class="dashboard-header">
        <div class="dashboard-eyebrow">FINANCIAL RISK INTELLIGENCE</div>
        <h1>🛡️ AI-Powered Financial Fraud Detection &amp; Monitoring System</h1>
        <p>
            Intelligent transaction monitoring, fraud risk assessment,
            and investigative analytics.
        </p>
    </div>
        """,
        unsafe_allow_html=True,
    )


    st.subheader("Model Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Model", "XGBoost")
    col2.metric(
        "Decision Threshold",
        f"{model_bundle['threshold']:.2f}",
    )
    col3.metric(
        "Input Features",
        len(model_bundle["feature_names"]),
    )

    with st.expander("Model Configuration & Features"):
        st.write("**Model:** XGBoost Classification Pipeline")
        st.write(
            "**Decision Threshold:**",
            model_bundle["threshold"],
        )
        st.write(
            "**Required Model Features:**",
            model_bundle["feature_names"],
        )
        st.caption(
            "Transactions flagged by the model require further "
            "investigation before fraud is confirmed."
        )

    # LATEST_ANALYSIS_SNAPSHOT_V1

    st.subheader("Latest Analysis Snapshot")

    st.caption(
        "Metrics from the latest analysis processed or loaded "
        "in this session. Not necessarily today's transactions."
    )

    snap_col1, snap_col2, snap_col3, snap_col4 = st.columns(4)

    if results is None:
        snap_col1.metric("Transactions Analyzed", "-")
        snap_col2.metric("Flagged Transactions", "-")
        snap_col3.metric("Flagged Rate", "-")
        snap_col4.metric("Flagged Transaction Value", "-")

        st.info(
            "No prediction results loaded yet. Open Fraud Detection "
            "to analyze a CSV file, or load an existing prediction "
            "report from Report Management."
        )

    else:
        snap_col1.metric(
            "Transactions Analyzed",
            f"{results['total_transactions']:,}",
        )

        snap_col2.metric(
            "Flagged Transactions",
            f"{results['flagged_transactions']:,}",
        )

        snap_col3.metric(
            "Flagged Rate",
            f"{results['flagged_rate']:.2f}%",
        )

        snap_col4.metric(
            "Flagged Transaction Value",
            f"{results['flagged_amount']:,.2f}",
        )

        st.caption(
            "Flagged transactions are model predictions, "
            "not confirmed cases of fraud. Amounts are "
            "shown in the source dataset's currency units."
        )

    # END LATEST_ANALYSIS_SNAPSHOT_V1


# ==================================================
# PAGE 2 — FRAUD DETECTION
# ==================================================

elif page == "Fraud Detection":

    st.header("Transaction Fraud Detection")

    st.write(
        "Upload financial transaction data to identify "
        "potentially suspicious transactions."
    )

    uploaded_file = st.file_uploader(
        "Upload Financial Transactions (CSV)",
        type=["csv"],
        on_change=reset_results,
    )

    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            preview = pd.read_csv(uploaded_file, nrows=10)

            st.subheader("Uploaded Transaction Preview")
            st.dataframe(
                preview,
                use_container_width=True,
                hide_index=True,
            )

            missing = [
                col for col in REQUIRED_COLUMNS
                if col not in preview.columns
            ]

            if missing:
                st.error(
                    "Missing required columns: " + ", ".join(missing)
                )

            else:
                st.success("Required CSV columns are present.")
                st.caption(
                    f"Uploaded file size: "
                    f"{uploaded_file.size / (1024 * 1024):,.2f} MB"
                )

                if st.button("Run Fraud Detection", type="primary"):
                    temporary_path = None

                    try:
                        with st.spinner(
                            "Processing transactions in batches..."
                        ):
                            with tempfile.NamedTemporaryFile(
                                suffix=".csv",
                                delete=False,
                            ) as temporary_file:
                                temporary_path = Path(
                                    temporary_file.name
                                )
                                uploaded_file.seek(0)
                                shutil.copyfileobj(
                                    uploaded_file,
                                    temporary_file,
                                )

                            report_path = REPORT_DIR / (
                                f"fraud_predictions_{uuid4().hex[:12]}.csv"
                            )

                            results = process_large_csv(
                                input_path=temporary_path,
                                output_path=report_path,
                                chunk_size=50000,
                            )

                            st.session_state["batch_results"] = results

                            # AUTOMATIC_PREDICTION_CLOUD_UPLOAD_V1
                            # Prediction results remain available if
                            # cloud storage is temporarily unavailable.
                            from src.cloud_report_upload import upload_cloud_report

                            try:
                                upload_result = upload_cloud_report(
                                    report_path
                                )

                                results["cloud_saved"] = True
                                results["cloud_object_path"] = (
                                    upload_result["object_path"]
                                )
                                results["cloud_storage_error"] = None

                            except Exception as cloud_error:
                                results["cloud_saved"] = False
                                results["cloud_object_path"] = None
                                results["cloud_storage_error"] = str(
                                    cloud_error
                                )


                        st.success(
                            "Batch fraud detection completed successfully."
                        )

                        if results.get("cloud_saved"):
                            st.success(
                                "Prediction report saved successfully "
                                "to your private Supabase cloud folder."
                            )
                        else:
                            st.warning(
                                "Prediction completed, but the report "
                                "was NOT saved to cloud storage. "
                                "It is available only in the current "
                                "application filesystem."
                            )
                            st.caption(
                                results.get("cloud_storage_error")
                                or "Cloud storage unavailable."
                            )
                        st.info(
                            "View results in Overview (Home), "
                            "Fraud Analytics (Charts), or "
                            "Transaction Investigation (Review)."
                        )

                    except Exception as error:
                        st.session_state.pop("batch_results", None)
                        st.session_state.pop("investigation_results", None)
                        st.error("Batch fraud detection failed.")
                        st.error(str(error))

                    finally:
                        if temporary_path is not None:
                            temporary_path.unlink(missing_ok=True)

        except Exception as error:
            st.error("Unable to read the uploaded CSV.")
            st.error(str(error))


# ==================================================
# PAGE 3 — FRAUD ANALYTICS
# ==================================================

elif page == "Fraud Analytics":

    if results is None:
        st.header("Fraud Analytics")
        st.info("Run fraud detection first to view transaction analytics.")

    else:
        st.header("Fraud Analytics")

        # ------------------------------------------
        # PROFESSIONAL FRAUD CLASSIFICATION CHART
        # ------------------------------------------

        chart_col1, chart_col2 = st.columns(2)

        legitimate_count = (
            results["total_transactions"]
            - results["flagged_transactions"]
        )

        classification_data = pd.DataFrame({
            "Classification": [
                "Legitimate",
                "Flagged Fraud",
            ],
            "Transactions": [
                legitimate_count,
                results["flagged_transactions"],
            ],
        })

        classification_data["Share (%)"] = (
            classification_data["Transactions"]
            / results["total_transactions"]
            * 100
        )

        type_summary = pd.DataFrame(
            results["transaction_type_summary"]
        )

        with chart_col1:
            st.subheader(
                "Fraud Classification Distribution"
            )

            classification_base = alt.Chart(
                classification_data
            ).encode(
                y=alt.Y(
                    "Classification:N",
                    sort=[
                        "Legitimate",
                        "Flagged Fraud",
                    ],
                    title=None,
                ),
                x=alt.X(
                    "Transactions:Q",
                    scale=alt.Scale(type="symlog"),
                    title="Transactions (SymLog Scale)",
                ),
            )

            classification_bars = (
                classification_base
                .mark_bar(size=35, cornerRadiusEnd=5)
                .encode(
                    color=alt.Color(
                        "Classification:N",
                        scale=alt.Scale(
                            domain=[
                                "Legitimate",
                                "Flagged Fraud",
                            ],
                            range=[
                                "#2675BF",
                                "#D45353",
                            ],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        "Classification:N",
                        alt.Tooltip(
                            "Transactions:Q",
                            format=",",
                        ),
                        alt.Tooltip(
                            "Share (%):Q",
                            format=".2f",
                        ),
                    ],
                )
            )

            classification_labels = (
                classification_base
                .mark_text(
                    align="left",
                    baseline="middle",
                    dx=6,
                    fontWeight="bold",
                    color="#334155",
                )
                .encode(
                    text=alt.Text(
                        "Transactions:Q",
                        format=",",
                    )
                )
            )

            classification_chart = (
                classification_bars
                + classification_labels
            ).properties(height=230)

            st.altair_chart(
                classification_chart,
                use_container_width=True,
            )

            st.caption(
                "A SymLog scale makes both classes "
                "visible despite the imbalance. "
                "Counts and percentages are unchanged."
            )

        # ------------------------------------------
        # FLAGGED TRANSACTIONS BY TYPE
        # ------------------------------------------

        with chart_col2:
            st.subheader(
                "Flagged Transactions by Type"
            )

            flagged_by_type = (
                type_summary
                .sort_values(
                    "Flagged",
                    ascending=False,
                )
                .copy()
            )

            type_base = alt.Chart(
                flagged_by_type
            ).encode(
                y=alt.Y(
                    "Transaction Type:N",
                    sort="-x",
                    title=None,
                ),
                x=alt.X(
                    "Flagged:Q",
                    title="Flagged Transactions",
                    scale=alt.Scale(zero=True),
                ),
            )

            type_bars = type_base.mark_bar(
                color="#D45353",
                size=23,
                cornerRadiusEnd=4,
            ).encode(
                tooltip=[
                    "Transaction Type:N",
                    alt.Tooltip(
                        "Total:Q",
                        format=",",
                    ),
                    alt.Tooltip(
                        "Flagged:Q",
                        format=",",
                    ),
                ],
            )

            type_labels = type_base.mark_text(
                align="left",
                baseline="middle",
                dx=5,
                color="#334155",
                fontWeight="bold",
            ).encode(
                text=alt.Text(
                    "Flagged:Q",
                    format=",",
                )
            )

            type_chart = (
                type_bars + type_labels
            ).properties(height=230)

            st.altair_chart(
                type_chart,
                use_container_width=True,
            )

            st.caption(
                "Counts of model-flagged transactions "
                "for each transaction type."
            )

        st.subheader("Transaction Type Summary")
        st.dataframe(
            type_summary.sort_values("Flagged", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Flagged transactions are model predictions, "
            "not confirmed cases of fraud."
        )

        st.header("Transaction Amount and Risk Analysis")

        required_analytics = [
            "average_legitimate_amount",
            "average_flagged_amount",
            "amount_distribution",
            "probability_distribution",
        ]

        missing_analytics = [
            key for key in required_analytics
            if key not in results
        ]

        if missing_analytics:
            st.info(
                "New amount and probability analytics are available "
                "after running fraud detection again."
            )

        else:
            avg_col1, avg_col2 = st.columns(2)

            avg_col1.metric(
                "Average Legitimate Amount",
                f"{results['average_legitimate_amount']:,.2f}",
            )
            avg_col2.metric(
                "Average Flagged Amount",
                f"{results['average_flagged_amount']:,.2f}",
            )

            st.caption(
                "Amounts are shown in dataset units. "
                "Flagged transactions are model predictions."
            )

            amount_data = pd.DataFrame(
                results["amount_distribution"]
            )
            probability_data = pd.DataFrame(
                results["probability_distribution"]
            )

            # ==========================================
            # TRANSACTION AMOUNT DISTRIBUTION
            # ==========================================

            # ==================================================
            # TRANSACTION AMOUNT DISTRIBUTION
            # ==================================================

            st.subheader("Transaction Amount Distribution")

            amount_order = [
                "Below 1K",
                "1K - 10K",
                "10K - 100K",
                "100K - 1M",
                "1M - 10M",
                "10M+",
            ]

            amount_col1, amount_col2 = st.columns(2)

            def create_amount_chart(data, value_column, color):
                base = alt.Chart(data).encode(
                    y=alt.Y(
                        "Amount Range:N",
                        sort=amount_order,
                        title=None,
                        axis=alt.Axis(labelLimit=110),
                    ),
                    x=alt.X(
                        f"{value_column}:Q",
                        scale=alt.Scale(zero=True, nice=True),
                        title="Number of Transactions",
                    ),
                )

                bars = base.mark_bar(
                    color=color,
                    size=24,
                    cornerRadiusEnd=4,
                ).encode(
                    tooltip=[
                        alt.Tooltip(
                            "Amount Range:N",
                            title="Amount Range",
                        ),
                        alt.Tooltip(
                            f"{value_column}:Q",
                            title="Transactions",
                            format=",",
                        ),
                    ],
                )

                labels = base.mark_text(
                    align="left",
                    baseline="middle",
                    dx=6,
                    color="#334155",
                    fontWeight="bold",
                ).encode(
                    text=alt.Text(
                        f"{value_column}:Q",
                        format=",",
                    )
                )

                return (bars + labels).properties(
                    height=300,
                    padding={"right": 38},
                )


            with amount_col1:
                st.markdown("**Legitimate Transactions**")

                legitimate_chart = create_amount_chart(
                    amount_data,
                    "Legitimate",
                    "#2675BF",
                )

                st.altair_chart(
                    legitimate_chart,
                    use_container_width=True,
                )


            with amount_col2:
                st.markdown("**Flagged Transactions**")

                flagged_chart = create_amount_chart(
                    amount_data,
                    "Flagged",
                    "#D45353",
                )

                st.altair_chart(
                    flagged_chart,
                    use_container_width=True,
                )


            st.caption(
                "Both charts use the same transaction amount ranges "
                "but independent linear scales. Compare patterns "
                "within each chart; bar lengths are not directly "
                "comparable between charts. Flagged transactions "
                "are model predictions."
            )


            # ==================================================
            # FRAUD PROBABILITY DISTRIBUTION
            # ==================================================

            st.subheader("Fraud Probability Distribution")

            probability_order = [
                "0 - 1%",
                "1 - 10%",
                "10 - 50%",
                "50 - 90%",
                "90 - 99%",
                "99 - 100%",
            ]

            probability_colors = [
                "#2675BF",
                "#60A5FA",
                "#EAB308",
                "#F59E0B",
                "#EA580C",
                "#D45353",
            ]

            probability_base = alt.Chart(
                probability_data
            ).encode(
                x=alt.X(
                    "Probability Range:N",
                    sort=probability_order,
                    title="Estimated Fraud Probability Range",
                    axis=alt.Axis(labelAngle=0, labelLimit=110),
                ),
                y=alt.Y(
                    "Transactions:Q",
                    scale=alt.Scale(
                        type="symlog",
                        domainMin=0,
                    ),
                    title="Number of Transactions (SymLog Scale)",
                ),
            )

            probability_bars = probability_base.mark_bar(
                cornerRadiusTopLeft=4,
                cornerRadiusTopRight=4,
            ).encode(
                color=alt.Color(
                    "Probability Range:N",
                    scale=alt.Scale(
                        domain=probability_order,
                        range=probability_colors,
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip(
                        "Probability Range:N",
                        title="Probability Range",
                    ),
                    alt.Tooltip(
                        "Transactions:Q",
                        title="Transactions",
                        format=",",
                    ),
                ],
            )

            probability_labels = probability_base.mark_text(
                align="center",
                baseline="bottom",
                dy=-6,
                fontWeight="bold",
                color="#334155",
            ).encode(
                text=alt.Text(
                    "Transactions:Q",
                    format=",",
                )
            )

            probability_chart = (
                probability_bars + probability_labels
            ).properties(
                height=340,
                padding={"top": 24},
            )

            st.altair_chart(
                probability_chart,
                use_container_width=True,
            )

            st.caption(
                "Bars show the number of transactions within each "
                "estimated fraud probability range. The SymLog scale "
                "makes smaller groups easier to see. The model uses "
                f"a decision threshold of {model_bundle['threshold']:.2f}. "
                "Predicted probabilities are not confirmed fraud cases."
            )

            with st.expander("View Distribution Data"):
                st.write("Transaction Amount Distribution")
                st.dataframe(amount_data, hide_index=True)

                st.write("Fraud Probability Distribution")
                st.dataframe(probability_data, hide_index=True)


# ==================================================
# PAGE 4 — TRANSACTION INVESTIGATION
# ==================================================

elif page == "Transaction Investigation":

    if results is None:
        st.header("Transaction Investigation")
        st.info(
            "Run fraud detection first to investigate transactions."
        )

    else:
        st.header("Transaction Investigation")

        st.write(
            "Filter the saved prediction results to investigate "
            "potentially suspicious transactions."
        )

        st.markdown("#### Investigation Criteria")

        st.caption(
            "Select the transaction characteristics you want "
            "to investigate. Filters apply to the full saved "
            "prediction report, not just the preview."
        )

        with st.form("investigation_filters"):

            filter_col1, filter_col2 = st.columns(
                2,
                gap="large",
            )

            with filter_col1:

                selected_type = st.selectbox(
                    "Transaction Type",
                    [
                        "All",
                        "TRANSFER",
                        "CASH_OUT",
                        "CASH_IN",
                        "PAYMENT",
                        "DEBIT",
                    ],
                    help=(
                        "Filter transactions by their "
                        "financial transaction type."
                    ),
                )

                minimum_amount = st.number_input(
                    "Minimum Transaction Amount",
                    min_value=0.0,
                    value=0.0,
                    step=1000.0,
                    format="%.2f",
                    help=(
                        "Include transactions with an amount "
                        "greater than or equal to this value."
                    ),
                )

            with filter_col2:

                selected_classification = st.selectbox(
                    "Prediction Classification",
                    [
                        "Flagged",
                        "Legitimate",
                        "All",
                    ],
                    help=(
                        "Choose model-flagged transactions, "
                        "legitimate predictions, or both."
                    ),
                )

                minimum_probability = st.slider(
                    "Minimum Fraud Probability",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.99,
                    step=0.01,
                    format="%.2f",
                    help=(
                        "Include transactions whose estimated "
                        "fraud probability meets or exceeds "
                        "the selected value."
                    ),
                )

            st.divider()

            limit_maximum = st.checkbox(
                "Set a maximum transaction amount",
                value=False,
                help=(
                    "Enable an upper transaction amount "
                    "limit for the investigation."
                ),
            )

            maximum_amount = None

            if limit_maximum:

                maximum_amount = st.number_input(
                    "Maximum Transaction Amount",
                    min_value=0.0,
                    value=1000000.0,
                    step=1000.0,
                    format="%.2f",
                )

            st.caption(
                "The investigation uses model predictions. "
                "A flagged transaction is not necessarily "
                "a confirmed fraudulent transaction."
            )

            search_clicked = st.form_submit_button(
                "Apply Investigation Filters",
                type="primary",
                use_container_width=True,
            )

        source_report = Path(results["output_path"])

        if search_clicked:
            st.session_state.pop("investigation_results", None)

            if not source_report.is_file():
                st.error("The prediction report could not be found.")

            else:
                try:
                    investigation_path = REPORT_DIR / (
                        f"investigation_{uuid4().hex[:12]}.csv"
                    )

                    with st.spinner("Filtering prediction records..."):
                        investigation = filter_prediction_report(
                            input_path=source_report,
                            output_path=investigation_path,
                            transaction_type=selected_type,
                            classification=selected_classification,
                            min_amount=minimum_amount,
                            max_amount=maximum_amount,
                            min_probability=minimum_probability,
                            chunk_size=50000,
                            preview_limit=1000,
                        )

                    investigation["source_report"] = str(source_report)
                    st.session_state["investigation_results"] = investigation

                    # AUTOMATIC_INVESTIGATION_CLOUD_UPLOAD_V1
                    # Cloud errors must not invalidate investigation results.
                    from src.cloud_report_upload import upload_cloud_report

                    try:
                        cloud_result = upload_cloud_report(
                            investigation_path
                        )

                        investigation["cloud_saved"] = True
                        investigation["cloud_object_path"] = (
                            cloud_result["object_path"]
                        )
                        investigation["cloud_storage_error"] = None

                    except Exception as cloud_error:
                        investigation["cloud_saved"] = False
                        investigation["cloud_object_path"] = None
                        investigation["cloud_storage_error"] = str(
                            cloud_error
                        )

                    st.success("Investigation filtering completed.")

                    if investigation.get("cloud_saved"):
                        st.success(
                            "Investigation report saved successfully "
                            "to your private Supabase cloud folder."
                        )
                    else:
                        st.warning(
                            "Investigation completed, but the report "
                            "was NOT saved to Supabase cloud storage. "
                            "The local report may be lost after an "
                            "application restart."
                        )
                        st.caption(
                            investigation.get("cloud_storage_error")
                            or "Cloud storage unavailable."
                        )

                except Exception as error:
                    st.error(f"Investigation failed: {error}")

        investigation = st.session_state.get(
            "investigation_results"
        )

        if (
            investigation is not None
            and investigation.get("source_report") == str(source_report)
        ):
            st.subheader("Investigation Results")

            inv_col1, inv_col2 = st.columns(2)

            inv_col1.metric(
                "Matching Transactions",
                f"{investigation['matched_transactions']:,}",
            )
            inv_col2.metric(
                "Matching Transaction Value",
                f"{investigation['matched_amount']:,.2f}",
            )

            st.caption(
                f"Scanned {investigation['scanned_transactions']:,} "
                "transactions. Showing up to 1,000 matching records."
            )

            if investigation["matched_transactions"] == 0:
                st.info(
                    "No transactions match the selected filters. "
                    "Try adjusting the transaction type, amount "
                    "range, classification, or probability."
                )
            else:
                # Professional investigation results table

                full_preview = investigation["preview"].copy()

                # Prioritise essential investigation fields.
                priority_columns = [
                    "type",
                    "amount",
                    "fraud_probability",
                    "step",
                    "nameOrig",
                    "nameDest",
                    "oldbalanceOrg",
                    "oldbalanceDest",
                ]

                available_columns = [
                    col for col in priority_columns
                    if col in full_preview.columns
                ]

                display_data = full_preview[
                    available_columns
                ].copy()

                # Keep monetary values numeric for correct sorting.
                numeric_columns = [
                    "amount",
                    "oldbalanceOrg",
                    "oldbalanceDest",
                ]

                for col in numeric_columns:
                    if col in display_data.columns:
                        display_data[col] = pd.to_numeric(
                            display_data[col],
                            errors="coerce",
                        )

                # Display model probability as a percentage.
                if "fraud_probability" in display_data.columns:
                    display_data["fraud_probability"] = (
                        pd.to_numeric(
                            display_data["fraud_probability"],
                            errors="coerce",
                        ) * 100
                    )

                # Professional column names.
                column_names = {
                    "type": "Transaction Type",
                    "amount": "Transaction Amount",
                    "fraud_probability": "Fraud Probability (%)",
                    "step": "Transaction Step",
                    "nameOrig": "Source Account",
                    "nameDest": "Destination Account",
                    "oldbalanceOrg": "Source Balance Before",
                    "oldbalanceDest": "Destination Balance Before",
                }

                display_data = display_data.rename(
                    columns=column_names
                )

                # Format displayed values without converting
                # numeric columns into strings.
                format_rules = {}

                for col in [
                    "Transaction Amount",
                    "Source Balance Before",
                    "Destination Balance Before",
                ]:
                    if col in display_data.columns:
                        format_rules[col] = "{:,.2f}"

                if "Fraud Probability (%)" in display_data.columns:
                    format_rules["Fraud Probability (%)"] = "{:.2f}%"

                if "Transaction Step" in display_data.columns:
                    display_data["Transaction Step"] = pd.to_numeric(
                        display_data["Transaction Step"],
                        errors="coerce",
                    )
                    format_rules["Transaction Step"] = "{:,.0f}"

                formatted_table = display_data.style.format(
                    format_rules,
                    na_rep="?",
                )

                                # Select investigation table layout
                table_view = st.radio(
                    "Investigation Table View",
                    ["Full Table", "Compact Table"],
                    horizontal=True,
                    key="investigation_table_view",
                    help="Select Compact Table for mobile devices.",
                )

                if table_view == "Compact Table":
                    compact_columns = [
                        "Transaction Type",
                        "Transaction Amount",
                        "Fraud Probability (%)",
                        "Transaction Step",
                    ]

                    compact_data = display_data[
                        compact_columns
                    ].copy()

                    compact_format_rules = {
                        column: rule
                        for column, rule in format_rules.items()
                        if column in compact_columns
                    }

                    st.dataframe(
                        compact_data.style.format(
                            compact_format_rules,
                            na_rep="?",
                        ),
                        use_container_width=True,
                        hide_index=True,
                        height=440,
                    )

                else:
                    st.dataframe(
                        formatted_table,
                        use_container_width=True,
                        hide_index=True,
                        height=440,
                    )

                # Retain all original columns for review.
                with st.expander(
                    "View Full Transaction Details"
                ):
                    st.dataframe(
                        full_preview,
                        use_container_width=True,
                        hide_index=True,
                        height=400,
                    )

                    st.caption(
                        "This view includes the original "
                        "transaction fields. If isFraud "
                        "is present, it represents the "
                        "dataset's known fraud label, "
                        "not the model prediction."
                    )

            filtered_path = Path(investigation["output_path"])

            if filtered_path.is_file():
                if filtered_path.stat().st_size <= 20 * 1024 * 1024:
                    st.download_button(
                        "Download Filtered Transactions",
                        data=filtered_path.read_bytes(),
                        file_name=filtered_path.name,
                        mime="text/csv",
                    )
                else:
                    st.info(
                        "The filtered report is available in "
                        f"the project Reports folder: {filtered_path}"
                    )

        st.subheader("Prediction Results Preview")
        st.caption("Displaying up to 1,000 transactions.")
        st.dataframe(
            results["result_preview"],
            use_container_width=True,
        )

        st.subheader("Potentially Fraudulent Transactions")
        st.caption("Displaying up to 1,000 flagged transactions.")
        st.dataframe(
            results["flagged_preview"],
            use_container_width=True,
        )

        output_path = Path(results["output_path"])

        if output_path.is_file():
            st.info(
                f"Complete prediction results saved to: {output_path}"
            )

            if output_path.stat().st_size <= 20 * 1024 * 1024:
                with output_path.open("rb") as report_file:
                    st.download_button(
                        "Download Prediction Results",
                        data=report_file.read(),
                        file_name=output_path.name,
                        mime="text/csv",
                    )
            else:
                st.warning(
                    "The full report is too large for direct "
                    "browser download in this version. "
                    "Access it from the project's Reports folder."
                )


# ==================================================
# PAGE 5 — REPORT MANAGEMENT
# ==================================================

elif page == "Report Management":

    st.header("Report Management")

    st.write(
        "View prediction and investigation reports saved "
        "in the project's Reports folder."
    )


    # SAVED_REPORT_LOADING_V1
    st.subheader("Load Saved Prediction Report")

    st.caption(
        "Reopen a previously processed prediction report "
        "without running the XGBoost model again."
    )

    saved_prediction_files = sorted(
        (
            path
            for path in REPORT_DIR.glob(
                "fraud_predictions_*.csv"
            )
            if path.is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not saved_prediction_files:
        st.info(
            "No saved prediction reports are available."
        )

    else:
        saved_report_names = [
            path.name for path in saved_prediction_files
        ]

        selected_saved_report = st.selectbox(
            "Select Saved Prediction Report",
            options=saved_report_names,
            key="selected_saved_prediction_report",
        )

        if st.session_state.pop(
            "_saved_report_loaded_notice", False
        ):
            st.success(
                "Saved prediction report loaded successfully. "
                "Open Home, Charts or Review to examine it."
            )

        if st.button(
            "Load Selected Report",
            key="load_selected_prediction_report",
            type="primary",
        ):
            try:
                from src.saved_report_loader import (
                    load_saved_prediction_report,
                )

                selected_path = (
                    REPORT_DIR / selected_saved_report
                )

                with st.spinner(
                    "Loading saved prediction results..."
                ):
                    loaded_results = (
                        load_saved_prediction_report(
                            report_path=selected_path,
                            reports_dir=REPORT_DIR,
                            chunk_size=50000,
                        )
                    )

                st.session_state[
                    "batch_results"
                ] = loaded_results

                st.session_state.pop(
                    "investigation_results",
                    None,
                )

                st.session_state[
                    "_saved_report_loaded_notice"
                ] = True

                st.rerun()

            except Exception as error:
                st.error(
                    "Unable to load the selected report."
                )
                st.error(str(error))



    # SUPABASE_SAVED_PREDICTION_LOADING_V1
    st.subheader("Load Cloud Prediction Report")

    st.caption(
        "Reopen a prediction report saved in Supabase "
        "without rerunning the XGBoost model."
    )

    try:
        from src.cloud_report_manager import list_cloud_reports

        cloud_prediction_inventory = list_cloud_reports()

        cloud_prediction_inventory = (
            cloud_prediction_inventory.loc[
                cloud_prediction_inventory["Report Type"]
                == "Prediction"
            ]
        )

        cloud_prediction_names = (
            cloud_prediction_inventory["Filename"].tolist()
        )

        if not cloud_prediction_names:
            st.info(
                "No cloud prediction reports are available "
                "for this Google account."
            )

        else:
            chosen_cloud_report = st.selectbox(
                "Select Cloud Prediction Report",
                options=cloud_prediction_names,
                key="selected_cloud_prediction_report",
            )

            if st.session_state.pop(
                "_cloud_prediction_loaded_notice",
                False,
            ):
                st.success(
                    "Cloud prediction report loaded successfully. "
                    "Open Overview, Fraud Analytics, or "
                    "Transaction Investigation to examine it."
                )

            if st.button(
                "Load Cloud Report",
                key="load_cloud_prediction_report_v1",
                type="primary",
            ):
                from src.cloud_report_download import (
                    download_cloud_report,
                )
                from src.saved_report_loader import (
                    load_saved_prediction_report,
                )

                try:
                    cloud_local_path = (
                        REPORT_DIR / chosen_cloud_report
                    )

                    with st.spinner(
                        "Retrieving and loading cloud predictions..."
                    ):
                        if not cloud_local_path.exists():
                            download_result = (
                                download_cloud_report(
                                    chosen_cloud_report
                                )
                            )
                            cloud_local_path = Path(
                                download_result["local_path"]
                            )

                        elif (
                            cloud_local_path.is_symlink()
                            or not cloud_local_path.is_file()
                        ):
                            raise ValueError(
                                "Invalid existing local report."
                            )

                        loaded_cloud_results = (
                            load_saved_prediction_report(
                                report_path=cloud_local_path,
                                reports_dir=REPORT_DIR,
                                chunk_size=50000,
                            )
                        )

                    st.session_state[
                        "batch_results"
                    ] = loaded_cloud_results

                    st.session_state.pop(
                        "investigation_results",
                        None,
                    )

                    st.session_state[
                        "_cloud_prediction_loaded_notice"
                    ] = True

                    st.rerun()

                except Exception as error:
                    st.error(
                        "Unable to load the selected cloud report."
                    )
                    st.error(str(error))

    except Exception:
        st.error(
            "Unable to retrieve the cloud prediction list."
        )

    # END SUPABASE_SAVED_PREDICTION_LOADING_V1

    if st.button("Refresh Report List"):
        st.rerun()

    report_inventory = list_generated_reports(REPORT_DIR)

    if report_inventory.empty:
        st.info(
            "No generated prediction or investigation reports found."
        )

    else:
        report_count = len(report_inventory)

        total_bytes = sum(
            Path(path).stat().st_size
            for path in report_inventory["Path"]
        )

        report_col1, report_col2 = st.columns(2)

        report_col1.metric(
            "Saved Reports",
            f"{report_count:,}",
        )
        report_col2.metric(
            "Report Storage",
            f"{total_bytes / (1024 ** 2):,.2f} MB",
        )

        st.dataframe(
            report_inventory[
                [
                    "Filename",
                    "Report Type",
                    "Size (MB)",
                    "Created/Modified",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Only application-generated prediction and investigation "
            "reports are listed. Inactive reports can be deleted after "
            "explicit confirmation. Reports currently active in this "
            "session are protected."
        )


    # SUPABASE_REPORT_MANAGEMENT_INVENTORY_V1
    st.divider()
    st.subheader("Supabase Cloud Reports")

    st.caption(
        "Prediction and investigation reports stored in your "
        "private Supabase cloud folder."
    )

    try:
        from src.cloud_report_manager import list_cloud_reports

        cloud_inventory = list_cloud_reports()

        cloud_count = len(cloud_inventory)

        cloud_storage_mb = (
            cloud_inventory["Size (MB)"].sum()
            if not cloud_inventory.empty
            else 0.0
        )

        cloud_col1, cloud_col2 = st.columns(2)

        cloud_col1.metric(
            "Cloud Reports",
            f"{cloud_count:,}",
        )

        cloud_col2.metric(
            "Cloud Storage (approx.)",
            f"{cloud_storage_mb:,.2f} MB",
        )

        if cloud_inventory.empty:
            st.info(
                "No reports have been saved to your "
                "Supabase cloud folder."
            )
        else:
            st.dataframe(
                cloud_inventory[
                    [
                        "Filename",
                        "Report Type",
                        "Size (MB)",
                        "Created/Modified",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    except Exception:
        st.error(
            "Unable to retrieve Supabase cloud reports. "
            "Your existing local report management "
            "remains available."
        )

    # END SUPABASE_REPORT_MANAGEMENT_INVENTORY_V1

    # SUPABASE_REPORT_DOWNLOAD_UI_V1
    st.subheader("Download Cloud Report")
    st.caption(
        "Download a saved prediction or investigation CSV "
        "from your private Supabase storage."
    )

    try:
        from src.cloud_report_manager import list_cloud_reports
        from src.cloud_report_download import (
            download_cloud_report_bytes,
        )

        downloadable_reports = list_cloud_reports()

        if downloadable_reports.empty:
            st.info("No cloud reports are available for download.")
        else:
            selected_cloud_download = st.selectbox(
                "Select Cloud Report to Download",
                options=downloadable_reports["Filename"].tolist(),
                key="selected_cloud_report_download_v1",
            )

            if st.button(
                "Prepare Cloud Download",
                key="prepare_cloud_download_v1",
            ):
                try:
                    with st.spinner("Retrieving report from Supabase..."):
                        report_bytes = download_cloud_report_bytes(
                            selected_cloud_download
                        )

                    st.session_state["_cloud_download_v1"] = {
                        "account_id": account_id,
                        "filename": selected_cloud_download,
                        "content": report_bytes,
                    }

                    st.success("Cloud report ready for download.")

                except Exception:
                    st.session_state.pop(
                        "_cloud_download_v1", None
                    )
                    st.error(
                        "Unable to retrieve the selected cloud report."
                    )

            prepared = st.session_state.get("_cloud_download_v1")

            if (
                isinstance(prepared, dict)
                and prepared.get("account_id") == account_id
                and prepared.get("filename") == selected_cloud_download
            ):
                st.download_button(
                    "Download Selected CSV",
                    data=prepared["content"],
                    file_name=selected_cloud_download,
                    mime="text/csv",
                    key="download_prepared_cloud_csv_v1",
                )
            elif isinstance(prepared, dict):
                st.session_state.pop("_cloud_download_v1", None)

    except Exception:
        st.error("Unable to display cloud report downloads.")

    # END SUPABASE_REPORT_DOWNLOAD_UI_V1

    # SUPABASE_REPORT_DELETE_UI_V1
    st.divider()
    st.subheader("Delete Cloud Report")

    st.warning(
        "Deleting a cloud report permanently removes it from "
        "Supabase. Reports currently active in this session "
        "cannot be deleted."
    )

    try:
        from src.cloud_report_manager import list_cloud_reports
        from src.cloud_report_delete import delete_cloud_report

        deletion_inventory = list_cloud_reports()

        if deletion_inventory.empty:
            st.info("No cloud reports are available for deletion.")

        else:
            selected_cloud_delete = st.selectbox(
                "Select Cloud Report to Delete",
                options=deletion_inventory["Filename"].tolist(),
                key="selected_cloud_report_delete_v1",
            )

            selected_details = deletion_inventory.loc[
                deletion_inventory["Filename"]
                == selected_cloud_delete
            ].iloc[0]

            st.write(
                "Selected report:",
                selected_details["Filename"],
            )
            st.write(
                "Report type:",
                selected_details["Report Type"],
            )
            st.write(
                "File size:",
                f"{selected_details['Size (MB)']:.2f} MB",
            )

            active_cloud_paths = set()

            for session_key in (
                "batch_results",
                "investigation_results",
            ):
                session_result = st.session_state.get(
                    session_key
                )

                if isinstance(session_result, dict):
                    for field in (
                        "output_path",
                        "source_report",
                    ):
                        active_value = session_result.get(field)

                        if active_value:
                            active_cloud_paths.add(
                                str(Path(active_value).resolve())
                            )

            selected_local_path = (
                REPORT_DIR / selected_cloud_delete
            ).resolve()

            report_is_active = (
                str(selected_local_path) in active_cloud_paths
            )

            if report_is_active:
                st.info(
                    "This report is currently active in your "
                    "session and cannot be deleted."
                )

            with st.form("cloud_report_delete_form_v1"):

                cloud_delete_confirmed = st.checkbox(
                    "I understand that deleting this cloud "
                    "report is permanent.",
                    value=False,
                )

                cloud_delete_clicked = st.form_submit_button(
                    "Delete Selected Cloud Report",
                )

            if cloud_delete_clicked:

                if not cloud_delete_confirmed:
                    st.error(
                        "You must confirm cloud deletion."
                    )

                elif report_is_active:
                    st.error(
                        "An active report cannot be deleted."
                    )

                else:
                    try:
                        deletion_result = delete_cloud_report(
                            filename=selected_cloud_delete,
                            active_reports=list(
                                active_cloud_paths
                            ),
                            confirmed=True,
                        )

                        # Verify that Supabase no longer lists it.
                        remaining_reports = list_cloud_reports()

                        if (
                            selected_cloud_delete
                            in remaining_reports["Filename"].values
                        ):
                            st.error(
                                "Deletion could not be verified "
                                "in Supabase."
                            )
                        else:
                            # Remove a prepared browser download
                            # for the deleted report.
                            prepared_download = (
                                st.session_state.get(
                                    "_cloud_download_v1"
                                )
                            )

                            if (
                                isinstance(prepared_download, dict)
                                and prepared_download.get("filename")
                                == selected_cloud_delete
                            ):
                                st.session_state.pop(
                                    "_cloud_download_v1",
                                    None,
                                )

                            st.success(
                                "Cloud report deleted successfully: "
                                + deletion_result["filename"]
                            )

                            st.session_state[
                                "_cloud_deleted_notice_v1"
                            ] = deletion_result["filename"]

                            st.rerun()

                    except Exception:
                        st.error(
                            "Unable to delete the selected "
                            "cloud report."
                        )

    except Exception:
        st.error(
            "Unable to retrieve cloud reports for deletion."
        )

    # END SUPABASE_REPORT_DELETE_UI_V1




    st.subheader("Delete Saved Report")

    st.warning(
        "Deleting a report is permanent. Only reports that are "
        "not active in this session can be deleted."
    )

    active_report_paths = set()

    for session_key in [
        "batch_results",
        "investigation_results",
    ]:
        session_result = st.session_state.get(session_key)

        if isinstance(session_result, dict):
            report_path = session_result.get("output_path")

            if report_path:
                active_report_paths.add(
                    str(Path(report_path).resolve())
                )

            source_path = session_result.get("source_report")

            if source_path:
                active_report_paths.add(
                    str(Path(source_path).resolve())
                )

    if report_inventory.empty:
        st.info(
            "There are no reports available for deletion."
        )

    else:
        report_options = report_inventory["Filename"].tolist()

        selected_report = st.selectbox(
            "Select a report",
            options=report_options,
            key="report_to_delete",
        )

        selected_path = REPORT_DIR / selected_report

        report_is_active = (
            str(selected_path.resolve()) in active_report_paths
        )

        if report_is_active:
            st.info(
                "This report is currently active and cannot be deleted."
            )

        selected_details = report_inventory.loc[
            report_inventory["Filename"] == selected_report
        ].iloc[0]

        st.write(
            "Selected report:",
            selected_details["Filename"],
        )
        st.write(
            "Report type:",
            selected_details["Report Type"],
        )
        st.write(
            "File size:",
            f"{selected_details['Size (MB)']:.2f} MB",
        )

        with st.form("delete_report_form"):
            confirmed = st.checkbox(
                "I understand that deleting this report is permanent.",
                value=False,
            )

            delete_clicked = st.form_submit_button(
                "Delete Selected Report",
                disabled=report_is_active,
            )

        if delete_clicked:
            if not confirmed:
                st.error(
                    "You must confirm deletion before continuing."
                )

            else:
                try:
                    result = delete_generated_report(
                        report_dir=REPORT_DIR,
                        filename=selected_report,
                        active_reports=list(active_report_paths),
                        confirmed=True,
                    )

                    st.success(
                        "Report deleted: " + result["filename"]
                    )
                    st.rerun()

                except Exception as error:
                    st.error(
                        f"Unable to delete report: {error}"
                    )
