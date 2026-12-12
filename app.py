"""
AI Product Analyst: Interactive Dashboard
- Free web scraping + LLM analysis on Groq
- Requires: a free Groq API key in .env

TODO: Start the app with:
  streamlit run app.py
"""

import os
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scraper import ProductScraper
from analyzer import IntelligenceAnalyzer

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="AI Product Analyst",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5em;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-card {
        border-radius: 10px;
        padding: 20px;
        background-color: #f0f2f6;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# INITIALIZE SESSION STATE & COMPONENTS
# ============================================================================

if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
    st.session_state.scraped_data = []
    st.session_state.extracted_json = []
    st.session_state.aggregated_metrics = None
    st.session_state.final_report = None
    st.session_state.target_company = ""

scraper = ProductScraper()
# ============================================================================
# HEADER
# ============================================================================

st.markdown('<p class="main-header">🎯 AI Product Analyst & Competitor Intelligence</p>', unsafe_allow_html=True)
st.write("""
**Extract competitive intelligence from live web reviews.**

📊 What this does:
- Scrapes product reviews from multiple sources (no search API key needed)
- Uses an LLM on Groq to analyze pain points, features, competitors
- Generates executive strategy reports
- Visualizes market sentiment and trends

---
""")

# ============================================================================
# SIDEBAR: INPUT & CONTROLS
# ============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")

    # Input company name
    target_company = st.text_input(
        label="📌 Target Product/Company",
        placeholder="e.g., Notion, Zoom, ClickUp, Figma",
        value=st.session_state.target_company
    )

    st.divider()

    # Model selection
    model_choice = st.selectbox(
        label="🤖 LLM Model (Groq)",
        options=["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
        help="20b is faster. 120b is larger."
    )

    try:
        analyzer = IntelligenceAnalyzer(model_name=model_choice)
    except ValueError as e:
        analyzer = None
        st.error(f"⚠ {e}")

    st.divider()

    # Run analysis button
    if analyzer is None:
        st.error("❌ Groq is not set up")
        run_analysis = False
    else:
        run_analysis = st.button(
            label="🚀 Run Full Analysis",
            key="run_button",
            type="primary",
            use_container_width=True
        )

    st.divider()

    st.subheader("📚 How It Works")
    st.markdown("""
    1. **Search** — Finds reviews across web
    2. **Scrape** — Extracts main text content
    3. **Analyze** — LLM extracts insights
    4. **Aggregate** — Frequency tables & trends
    5. **Synthesize** — CEO-level report
    """)

# ============================================================================
# MAIN LOGIC: RUN ANALYSIS PIPELINE
# ============================================================================

if run_analysis and target_company:
    st.session_state.target_company = target_company

    # --- STAGE 1: SCRAPE ---
    with st.spinner("🔍 Stage 1: Scraping reviews from the web..."):
        st.session_state.scraped_data = scraper.run(target_company)

    if not st.session_state.scraped_data:
        st.error("❌ Could not find any data. Try a different product name or check your internet connection.")
        st.stop()

    st.success(f"✓ Found {len(st.session_state.scraped_data)} high-quality sources")

    # --- STAGE 2: ANALYZE WITH LLM ---
    with st.spinner("🤖 Stage 2: Analyzing with the LLM (may pause for rate limits)..."):
        try:
            st.session_state.extracted_json = analyzer.analyze_batch(
                st.session_state.scraped_data
            )
        except Exception as e:
            st.error(f"❌ LLM analysis failed: {str(e)}")
            st.stop()

    if not st.session_state.extracted_json:
        st.error("❌ LLM failed to extract data. Check your Groq API key and rate limit.")
        st.stop()

    st.success(f"✓ LLM analyzed {len(st.session_state.extracted_json)} sources")

    # --- STAGE 3: AGGREGATE & NORMALIZE ---
    all_pains = []
    all_features = []
    all_comps = []
    sentiment_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}

    for item in st.session_state.extracted_json:
        # Keep the source link next to each finding
        all_pains.extend([(p, item["source"]) for p in item.get("pain_points", [])])
        all_features.extend([(f, item["source"]) for f in item.get("feature_requests", [])])
        all_comps.extend([
            c.upper() for c in item.get("competitors", [])
            if c.lower() not in target_company.lower()
        ])

        # Count sentiment
        sent = item.get("sentiment", "Neutral")
        if sent in sentiment_counts:
            sentiment_counts[sent] += 1

    with st.spinner("🧩 Grouping similar findings..."):
        pain_groups = analyzer.group_similar(all_pains)
        feature_groups = analyzer.group_similar(all_features)

    # Create frequency tables with Pandas
    df_pains = pd.DataFrame(
        [(g["label"], len(g["sources"])) for g in pain_groups],
        columns=["Pain Point", "Sources"]
    )
    df_features = pd.DataFrame(
        [(g["label"], len(g["sources"])) for g in feature_groups],
        columns=["Feature Request", "Sources"]
    )

    df_comps = pd.Series(all_comps).value_counts().reset_index(name="Mentions")
    df_comps.columns = ["Competitor", "Mentions"]

    st.session_state.aggregated_metrics = {
        "pain_points": df_pains,
        "feature_requests": df_features,
        "competitors": df_comps,
        "sentiment": sentiment_counts,
        "pain_groups": pain_groups,
        "feature_groups": feature_groups
    }

    st.success("✓ Grouped and counted the findings")

    # --- STAGE 4: GENERATE EXECUTIVE REPORT ---
    with st.spinner("📝 Stage 3: Generating executive strategy report..."):
        agg_dict = {
            "pain_points": {
                f"{g['label']} (in {len(g['sources'])} sources)": len(g["sources"])
                for g in pain_groups
            },
            "feature_requests": {
                f"{g['label']} (in {len(g['sources'])} sources)": len(g["sources"])
                for g in feature_groups
            },
            "competitors": dict(zip(df_comps["Competitor"], df_comps["Mentions"])),
            "sentiment": sentiment_counts
        }
        st.session_state.final_report = analyzer.generate_final_insights(
            target_company,
            agg_dict
        )

    st.success("✓ Executive report generated")

    st.session_state.analysis_complete = True

# ============================================================================
# DISPLAY RESULTS
# ============================================================================

if st.session_state.analysis_complete:
    st.divider()

    st.header(f"📊 Market Intelligence Dashboard: {st.session_state.target_company}")

    # --- ROW 1: SENTIMENT & COMPETITORS ---
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("😊 User Sentiment Breakdown")
        df_sentiment = pd.DataFrame([
            {"Sentiment": k, "Count": v}
            for k, v in st.session_state.aggregated_metrics["sentiment"].items()
        ])

        # Pie chart with Plotly
        fig_pie = go.Figure(data=[
            go.Pie(
                labels=df_sentiment["Sentiment"],
                values=df_sentiment["Count"],
                hole=0.4,
                marker=dict(colors=["#2ecc71", "#f39c12", "#e74c3c"])
            )
        ])
        fig_pie.update_layout(height=400)
        st.plotly_chart(fig_pie, use_container_width=True)

        # Show percentages
        total = df_sentiment["Count"].sum()
        for _, row in df_sentiment.iterrows():
            pct = (row["Count"] / total * 100) if total > 0 else 0
            st.caption(f"{row['Sentiment']}: {pct:.1f}%")

    with col2:
        st.subheader("🏆 Top Competitors Mentioned")
        df_comps = st.session_state.aggregated_metrics["competitors"]

        if not df_comps.empty:
            fig_comps = go.Figure(data=[
                go.Bar(
                    x=df_comps["Mentions"].head(8),
                    y=df_comps["Competitor"].head(8),
                    orientation='h',
                    marker=dict(color="#3498db")
                )
            ])
            fig_comps.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_comps, use_container_width=True)
        else:
            st.info("No competitors explicitly mentioned")

    # --- ROW 2: PAIN POINTS & FEATURES ---
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("😤 Top User Pain Points")
        df_pains = st.session_state.aggregated_metrics["pain_points"]

        if not df_pains.empty:
            fig_pains = go.Figure(data=[
                go.Bar(
                    x=df_pains["Sources"].head(6),
                    y=df_pains["Pain Point"].head(6),
                    orientation='h',
                    marker=dict(color="#e74c3c")
                )
            ])
            fig_pains.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_pains, use_container_width=True)
        else:
            st.info("No pain points identified")

    with col4:
        st.subheader("✨ Most Requested Features")
        df_features = st.session_state.aggregated_metrics["feature_requests"]

        if not df_features.empty:
            fig_features = go.Figure(data=[
                go.Bar(
                    x=df_features["Sources"].head(6),
                    y=df_features["Feature Request"].head(6),
                    orientation='h',
                    marker=dict(color="#2ecc71")
                )
            ])
            fig_features.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_features, use_container_width=True)
        else:
            st.info("No feature requests identified")

    # --- ROW 3: DATA TABLES ---
    st.divider()

    col5, col6 = st.columns(2)

    for column, title, key in [
        (col5, "📋 Pain Points and Sources", "pain_groups"),
        (col6, "📋 Feature Requests and Sources", "feature_groups")
    ]:
        with column:
            st.subheader(title)
            for group in st.session_state.aggregated_metrics[key]:
                with st.expander(f"{group['label']} (sources: {len(group['sources'])})"):
                    st.write("Extracted as: " + "; ".join(group["wording"]))
                    for url in group["sources"]:
                        st.markdown(f"- <{url}>")

    # --- EXECUTIVE REPORT ---
    st.divider()
    st.header("📑 Executive Strategy Report")
    st.markdown(st.session_state.final_report)

    # --- SAVE TO DISK ---
    os.makedirs("reports", exist_ok=True)
    report_filename = f"reports/{st.session_state.target_company.lower().replace(' ', '_')}_report.md"

    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(f"# Market Intelligence Report: {st.session_state.target_company}\n\n")
        f.write(f"**Generated on:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(st.session_state.final_report)

    st.success(f"✓ Report saved to: `{report_filename}`")

    # Download button
    st.download_button(
        label="📥 Download Report as Markdown",
        data=st.session_state.final_report,
        file_name=f"{st.session_state.target_company.lower()}_report.md",
        mime="text/markdown"
    )

else:
    # Landing message
    st.info("👆 **Enter a product name in the sidebar and click 'Run Full Analysis' to start.**")
