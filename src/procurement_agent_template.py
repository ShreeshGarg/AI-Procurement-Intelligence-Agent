"""
===========================================================================
AI Procurement Intelligence Agent
===========================================================================

Author      : Shreesh Garg
Project     : AI Procurement Intelligence Agent
Track       : Agents for Business

Description
-----------
This module implements a Procurement Intelligence Agent that analyses
enterprise vendor quotations and recommends the best supplier.

This project demonstrates:

✓ AI Agents
✓ Prompt Engineering
✓ Tool Calling
✓ Context & Memory
✓ Structured Outputs
✓ Multi-step Reasoning

===========================================================================

"""

import json
import pandas as pd
import google.generativeai as genai

# -------------------------------------------------------------------------
# Configure Gemini API
# -------------------------------------------------------------------------

# Replace with your Gemini API Key
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-pro")


# =========================================================================
# Procurement Agent
# =========================================================================

class ProcurementIntelligenceAgent:

    def __init__(self):

        self.memory = []

    # ---------------------------------------------------------------------
    # Load Procurement Dataset
    # ---------------------------------------------------------------------

    def load_dataset(self, csv_path):

        df = pd.read_csv(csv_path)

        return df

    # ---------------------------------------------------------------------
    # Retrieve Vendor Information
    # ---------------------------------------------------------------------

    def get_vendor(self, dataframe, vendor):

        return dataframe[dataframe["Vendor"] == vendor]

    # ---------------------------------------------------------------------
    # Compare Vendors
    # ---------------------------------------------------------------------

    def compare_vendors(self, dataframe):

        comparison = dataframe.groupby("Vendor").agg(
            Average_Price=("Unit_Price", "mean"),
            Average_Delivery=("Delivery_Days", "mean"),
            Average_Risk=("Risk_Score", "mean"),
            Vendor_Rating=("Vendor_Rating", "mean"),
            Compliance=("Compliance_Score", "mean")
        )

        comparison = comparison.sort_values(
            by=[
                "Average_Risk",
                "Vendor_Rating"
            ],
            ascending=[True, False]
        )

        return comparison

    # ---------------------------------------------------------------------
    # Generate Prompt
    # ---------------------------------------------------------------------

    def build_prompt(self, dataframe):

        sample = dataframe.to_markdown(index=False)

        prompt = f"""

You are an Enterprise Procurement Expert.

Your job is to compare multiple vendor quotations and recommend the
best supplier.

Consider the following factors:

• Pricing

• Delivery Time

• Warranty

• Vendor Rating

• Compliance Score

• Risk Score

• Payment Terms

Provide:

1. Vendor Ranking

2. Business Risks

3. Recommended Vendor

4. Explanation

5. Executive Summary

Quotation Data

{sample}

"""

        return prompt

    # ---------------------------------------------------------------------
    # AI Recommendation
    # ---------------------------------------------------------------------

    def recommend_vendor(self, dataframe):

        prompt = self.build_prompt(dataframe)

        response = model.generate_content(prompt)

        self.memory.append(prompt)

        self.memory.append(response.text)

        return response.text

    # ---------------------------------------------------------------------
    # Procurement Summary
    # ---------------------------------------------------------------------

    def procurement_summary(self, dataframe):

        summary = {

            "Total Vendors":

                dataframe["Vendor"].nunique(),

            "Total Quotations":

                len(dataframe),

            "Average Price":

                round(dataframe["Unit_Price"].mean(), 2),

            "Average Risk":

                round(dataframe["Risk_Score"].mean(), 2),

            "Highest Rated Vendor":

                dataframe.sort_values(
                    "Vendor_Rating",
                    ascending=False
                ).iloc[0]["Vendor"]

        }

        return summary

    # ---------------------------------------------------------------------
    # Memory
    # ---------------------------------------------------------------------

    def show_memory(self):

        return self.memory

    # ---------------------------------------------------------------------
    # Save Report
    # ---------------------------------------------------------------------

    def save_report(self, report, filename="procurement_report.txt"):

        with open(filename, "w", encoding="utf8") as file:

            file.write(report)

        print("Report Saved Successfully")


# =========================================================================
# Tool Functions
# =========================================================================

def calculate_vendor_score(row):

    score = 0

    score += row["Vendor_Rating"] * 20

    score += row["Compliance_Score"]

    score += (100 - row["Risk_Score"])

    score += (50 - row["Delivery_Days"])

    return score


def rank_vendors(dataframe):

    dataframe = dataframe.copy()

    dataframe["Vendor_Score"] = dataframe.apply(
        calculate_vendor_score,
        axis=1
    )

    return dataframe.sort_values(
        "Vendor_Score",
        ascending=False
    )


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":

    agent = ProcurementIntelligenceAgent()

    dataset = agent.load_dataset(
        "enterprise_procurement_dataset_1000.csv"
    )

    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(agent.procurement_summary(dataset))

    print()

    print("=" * 60)
    print("VENDOR COMPARISON")
    print("=" * 60)

    print(agent.compare_vendors(dataset))

    print()

    print("=" * 60)
    print("TOP 10 VENDORS")
    print("=" * 60)

    ranked = rank_vendors(dataset)

    print(ranked.head(10))

    print()

    print("=" * 60)
    print("AI RECOMMENDATION")
    print("=" * 60)

    report = agent.recommend_vendor(
        ranked.head(20)
    )

    print(report)

    agent.save_report(report)