"""Read-only quality report presentation using the existing native theme."""

import streamlit as st

from src.datasets.state import ActiveDataset, get_quality_report


def quality_panel(active: ActiveDataset) -> None:
    st.header("Dataset health", anchor=False)
    with st.spinner("Analyzing dataset quality…"):
        report = get_quality_report(active)
    constants = int(report.columns["Constant"].sum()) if not report.columns.empty else 0
    with st.container(border=True):
        st.markdown(f"**{report.missing_total:,} missing cells** ({report.missing_pct:.2f}% of all cells) · "
                    f"**{report.duplicate_rows:,} duplicate rows** ({report.duplicate_pct:.2f}% of rows) · "
                    f"**{constants:,} constant columns**")
        st.caption("Duplicates count repeats after the first occurrence across all columns. "
                   "Constant means one distinct non-null value; all-null columns are reported separately as type issues.")
        if report.warnings.empty:
            st.markdown("No configured quality checks were triggered.")
            st.caption("This does not guarantee that the dataset is correct or suitable for modeling.")
        else:
            st.markdown(f"**{len(report.warnings):,} findings to review.** Start with missingness and repeated rows, "
                        "then check feature meaning. Nothing has been removed or transformed.")

    st.subheader("Quality warnings", anchor=False)
    if not report.warnings.empty:
        check = st.selectbox("Focus on a quality check", ["All checks", *report.warnings["Check"].unique()],
                             key=f"quality_check_{active.fingerprint}")
        findings = report.warnings if check == "All checks" else report.warnings[report.warnings["Check"] == check]
        st.dataframe(findings, hide_index=True, width="stretch", height="auto")
    else:
        st.caption("No warnings under the current thresholds.")
    with st.expander("Thresholds and interpretation"):
        t = report.thresholds
        st.markdown(
            f"- High missingness: **≥{t.high_missing_pct:g}%** of rows in a column.\n"
            "- Constant: exactly **one** non-null distinct value.\n"
            f"- Potential identifier: identifier-like name, or **≥{t.identifier_unique_ratio:.0%}** unique values "
            f"with at least **{t.identifier_min_values}** observations in a categorical/integer-valued column.\n"
            f"- High cardinality: **≥{t.high_cardinality_count}** categories and **≥{t.high_cardinality_ratio:.0%}** "
            "unique/non-null ratio.\n"
            f"- Potential type issue: **≥{t.type_match_ratio:.0%}** numeric, ISO-date or boolean-like text in a categorical column; "
            "also all-null columns and infinite numeric values.\n"
            "- Duplicate warning: any repeated row after the first.\n\n"
            "Heuristics suggest review, not automatic corrections. Thresholds are configurable in "
            "`src/datasets/quality.py` via `QualityThresholds`."
        )

    st.header("Numerical profile", anchor=False)
    st.caption("All numeric storage columns, including potential IDs and encoded categories. "
               "Statistics use finite non-null values; standard deviation is sample-based (n−1). "
               "Skewness requires at least three values and nonzero variation. Undefined results are blank.")
    if report.numerical.empty:
        st.caption("No numeric storage columns are available.")
    else:
        st.dataframe(report.numerical, hide_index=True, width="stretch")

    st.header("Categorical profile", anchor=False)
    st.caption("Categorical and boolean feature estimates. Counts exclude missing values; labels retain their original spelling.")
    if report.categorical.empty:
        st.caption("No categorical or boolean features are available.")
    else:
        name = st.selectbox("Inspect category distribution", list(report.distributions),
                            key=f"quality_category_{active.fingerprint}")
        summary = report.categorical.loc[report.categorical["Column"] == name].iloc[0]
        st.markdown(f"**{summary['Unique categories']:,} distinct categories** across **{summary['Non-null']:,} non-null values**.")
        st.text(f"Most frequent: {summary['Most frequent']} · Frequency: {summary['Frequency']:,}")
        if summary["Tied modes"] > 1:
            st.caption(f"{summary['Tied modes']:,} categories tie for the highest frequency; one is shown above.")
        st.caption(f"Top {report.thresholds.top_categories} categories; remaining categories are combined into a labeled aggregate.")
        st.dataframe(report.distributions[name], hide_index=True, width="stretch")
        with st.expander("Summary of all categorical features"):
            st.dataframe(report.categorical, hide_index=True, width="stretch")

    st.header("Column-level quality", anchor=False)
    st.caption("Missingness and quality flags alongside the existing structural profile. Unique counts exclude nulls.")
    st.dataframe(report.columns, hide_index=True, width="stretch", height=420,
                 column_config={"Column": st.column_config.TextColumn(pinned=True),
                                "Missing %": st.column_config.NumberColumn(format="%.2f%%")})
