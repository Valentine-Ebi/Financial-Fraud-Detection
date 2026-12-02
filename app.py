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
