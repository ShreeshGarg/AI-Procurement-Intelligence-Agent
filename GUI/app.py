import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI Procurement Intelligence Agent",
    page_icon="🤖",
    layout="wide"
)

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("⚙️ Configuration")

api_key = st.sidebar.text_input(
    "Gemini API Key",
    type="password"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Procurement CSV",
    type=["csv"]
)

# ==========================================================
# TITLE
# ==========================================================

st.title("🤖 AI Procurement Intelligence Agent")

st.markdown(
"""
Compare enterprise vendor quotations using AI and receive an
intelligent procurement recommendation.
"""
)

# ==========================================================
# LOAD DATA
# ==========================================================

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Loaded Successfully")

    # ======================================================
    # METRICS
    # ======================================================

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Quotations", len(df))

    c2.metric("Total Vendors", df["Vendor"].nunique())

    c3.metric(
        "Average Risk",
        round(df["Risk_Score"].mean(), 2)
    )

    c4.metric(
        "Average Rating",
        round(df["Vendor_Rating"].mean(), 2)
    )

    st.divider()

    # ======================================================
    # DATA PREVIEW
    # ======================================================

    st.subheader("Procurement Dataset")

    st.dataframe(df)

    # ======================================================
    # VENDOR COMPARISON
    # ======================================================

    st.subheader("Vendor Comparison")

    summary = (

        df.groupby("Vendor")

        .agg(

            Average_Price=("Unit_Price", "mean"),

            Average_Risk=("Risk_Score", "mean"),

            Vendor_Rating=("Vendor_Rating", "mean"),

            Compliance=("Compliance_Score", "mean"),

            Delivery=("Delivery_Days", "mean")

        )

        .sort_values(

            ["Average_Risk", "Vendor_Rating"],

            ascending=[True, False]

        )

    )

    st.dataframe(summary)

    # ======================================================
    # CHART
    # ======================================================

    st.subheader("Vendor Ratings")

    fig, ax = plt.subplots(figsize=(10,4))

    summary["Vendor_Rating"].plot(

        kind="bar",

        ax=ax

    )

    ax.set_ylabel("Rating")

    st.pyplot(fig)

    # ======================================================
    # TOP VENDOR
    # ======================================================

    st.subheader("🏆 Best Vendor (Calculated)")

    best_vendor = summary.index[0]

    st.success(best_vendor)

    # ======================================================
    # GEMINI
    # ======================================================

    if api_key:

        genai.configure(api_key=api_key)

        model = genai.GenerativeModel(
            "gemini-2.5-flash"
        )

        top = summary.head(5)

        prompt = f"""

You are an Enterprise Procurement Expert.

Below are the top vendors.

{top.to_markdown()}

Generate

1. Vendor Ranking

2. Procurement Risks

3. Best Vendor

4. Business Justification

5. Executive Summary

"""

        if st.button("Generate AI Recommendation"):

            with st.spinner("Analyzing quotations..."):

                response = model.generate_content(prompt)

            st.subheader("🤖 AI Recommendation")

            st.write(response.text)

else:

    st.info("Upload the procurement dataset to begin.")