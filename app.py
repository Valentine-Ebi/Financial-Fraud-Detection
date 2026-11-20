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


st.set_page_config(
    page_title="Financial Fraud Monitoring Dashboard",
    page_icon="🛡️",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_DIR / "Reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
]


@st.cache_resource
def get_model():
    return load_model_bundle()


def reset_results():
    st.session_state.pop("batch_results", None)


st.title("Financial Fraud Monitoring Dashboard")
st.write("AI-powered financial fraud detection using XGBoost.")

try:
    model_bundle = get_model()
except Exception as error:
    st.error("Unable to load the XGBoost model.")
    st.exception(error)
    st.stop()

st.success("XGBoost fraud detection model loaded successfully.")

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Model", "XGBoost")
col2.metric(
    "Decision Threshold",
    f"{model_bundle['threshold']:.2f}",
)
col3.metric(
    "Model Features",
    len(model_bundle["feature_names"]),
)

with st.expander("View Model Features"):
    st.write(model_bundle["feature_names"])

st.divider()
st.header("Transaction Fraud Detection")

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
        st.dataframe(preview, use_container_width=True)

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

                    st.success(
                        "Batch fraud detection completed successfully."
                    )

                except Exception as error:
                    st.session_state.pop("batch_results", None)
                    st.error("Batch fraud detection failed.")
                    st.error(str(error))

                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)

    except Exception as error:
        st.error("Unable to read the uploaded CSV.")
        st.error(str(error))

if "batch_results" in st.session_state:
    results = st.session_state["batch_results"]

    if "transaction_type_summary" not in results:
        st.session_state.pop("batch_results", None)
        st.warning(
            "Previous results do not contain the new analytics data. "
            "Please upload the CSV and run fraud detection again."
        )
        st.stop()

    st.divider()
    st.header("Fraud Detection Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{results['total_transactions']:,}",
    )
    col2.metric(
        "Flagged Transactions",
        f"{results['flagged_transactions']:,}",
    )
    col3.metric(
        "Flagged Rate",
        f"{results['flagged_rate']:.2f}%",
    )
    col4.metric(
        "Flagged Transaction Value",
        f"{results['flagged_amount']:,.2f}",
    )

    st.divider()
    st.header("Fraud Analytics")

    chart_col1, chart_col2 = st.columns(2)

    legitimate_count = (
        results["total_transactions"]
        - results["flagged_transactions"]
    )

    classification_data = pd.DataFrame({
        "Classification": ["Legitimate", "Flagged Fraud"],
        "Transactions": [
            legitimate_count,
            results["flagged_transactions"],
        ],
    })

    type_summary = pd.DataFrame(
        results["transaction_type_summary"]
    )

    with chart_col1:
        st.subheader("Fraud Classification Distribution")
        st.bar_chart(
            classification_data.set_index("Classification"),
            horizontal=True,
        )

    with chart_col2:
        st.subheader("Flagged Transactions by Type")

        flagged_by_type = type_summary.sort_values(
            "Flagged",
            ascending=False,
        )

        st.bar_chart(
            flagged_by_type.set_index("Transaction Type")[["Flagged"]],
            horizontal=True,
        )

    st.subheader("Transaction Type Summary")
    st.dataframe(
        type_summary.sort_values(
            "Flagged",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Flagged transactions are model predictions, "
        "not confirmed cases of fraud."
    )

    st.divider()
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

        st.subheader("Transaction Amount Distribution")

        amount_order = [
            "Below 1K",
            "1K - 10K",
            "10K - 100K",
            "100K - 1M",
            "1M - 10M",
            "10M+",
        ]

        amount_long = amount_data.melt(
            id_vars="Amount Range",
            value_vars=["Legitimate", "Flagged"],
            var_name="Classification",
            value_name="Transactions",
        )

        amount_chart = alt.Chart(amount_long).mark_bar().encode(
            x=alt.X(
                "Amount Range:N",
                sort=amount_order,
                title="Transaction Amount Range",
            ),
            y=alt.Y(
                "Transactions:Q",
                title="Number of Transactions",
            ),
            color=alt.Color(
                "Classification:N",
                title="Classification",
            ),
            xOffset="Classification:N",
            tooltip=[
                "Amount Range:N",
                "Classification:N",
                "Transactions:Q",
            ],
        )

        st.altair_chart(
            amount_chart,
            use_container_width=True,
        )

        st.caption(
            "Counts of transactions within each amount range. "
            "The two classifications share the same ranges."
        )

        st.subheader("Fraud Probability Distribution")

        probability_order = [
            "0 - 1%",
            "1 - 10%",
            "10 - 50%",
            "50 - 90%",
            "90 - 99%",
            "99 - 100%",
        ]

        probability_chart = alt.Chart(
            probability_data
        ).mark_bar().encode(
            x=alt.X(
                "Probability Range:N",
                sort=probability_order,
                title="Fraud Probability Range",
            ),
            y=alt.Y(
                "Transactions:Q",
                scale=alt.Scale(type="symlog"),
                title="Number of Transactions (SymLog Scale)",
            ),
            tooltip=[
                "Probability Range:N",
                "Transactions:Q",
            ],
        )

        st.altair_chart(
            probability_chart,
            use_container_width=True,
        )

        st.caption(
            "Distribution of estimated fraud probabilities. "
            "The model flags transactions at a threshold of "
            f"{model_bundle['threshold']:.2f}."
        )

        with st.expander("View Distribution Data"):
            st.write("Transaction Amount Distribution")
            st.dataframe(
                amount_data,
                hide_index=True,
            )

            st.write("Fraud Probability Distribution")
            st.dataframe(
                probability_data,
                hide_index=True,
            )

    st.divider()
    st.header("Transaction Investigation")

    st.write(
        "Filter the saved prediction results to investigate "
        "potentially suspicious transactions."
    )

    with st.form("investigation_filters"):
        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            selected_type = st.selectbox(
                "Transaction Type",
                [
                    "All", "TRANSFER", "CASH_OUT",
                    "CASH_IN", "PAYMENT", "DEBIT",
                ],
            )

            minimum_amount = st.number_input(
                "Minimum Transaction Amount",
                min_value=0.0,
                value=0.0,
            )

        with filter_col2:
            selected_classification = st.selectbox(
                "Prediction Classification",
                ["Flagged", "Legitimate", "All"],
            )

            minimum_probability = st.slider(
                "Minimum Fraud Probability",
                min_value=0.0,
                max_value=1.0,
                value=0.99,
                step=0.01,
                format="%.2f",
            )

        limit_maximum = st.checkbox(
            "Set a maximum transaction amount",
            value=False,
        )

        maximum_amount = None

        if limit_maximum:
            maximum_amount = st.number_input(
                "Maximum Transaction Amount",
                min_value=0.0,
                value=1000000.0,
            )

        search_clicked = st.form_submit_button(
            "Apply Investigation Filters",
            type="primary",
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

                with st.spinner(
                    "Filtering prediction records..."
                ):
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

                st.session_state["investigation_results"] = (
                    investigation
                )

                st.success("Investigation filtering completed.")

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
            st.dataframe(
                investigation["preview"],
                use_container_width=True,
                hide_index=True,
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


st.divider()
st.header("Report Management")

st.write(
    "View prediction and investigation reports saved "
    "in the project's Reports folder."
)

if st.button("Refresh Report List"):
    st.rerun()

report_inventory = list_generated_reports(REPORT_DIR)

if report_inventory.empty:
    st.info("No generated prediction or investigation reports found.")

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
        "Only application-generated prediction and "
        "investigation reports are listed. "
        "Inactive reports can be deleted after explicit "
        "confirmation. Reports currently active in this "
        "session are protected."
    )


st.subheader("Delete Saved Report")

st.warning(
    "Deleting a report is permanent. "
    "Only reports that are not active in this session "
    "can be deleted."
)

active_report_paths = set()

for session_key in ["batch_results", "investigation_results"]:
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
    st.info("There are no reports available for deletion.")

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
            "This report is currently active and "
            "cannot be deleted."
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
            "I understand that deleting this report "
            "is permanent.",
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
                    "Report deleted: "
                    + result["filename"]
                )

                st.rerun()

            except Exception as error:
                st.error(
                    f"Unable to delete report: {error}"
                )
