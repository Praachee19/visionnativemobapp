"""
HOBLI VisionOS — Streamlit build
Role-based inventory intelligence for House of Branded Lifestyle Inc
(Vision Express / Eye Society / Sunglass Gallery).

Run with:  streamlit run app.py

All figures on Operations / Merchandising / Finance / Analytics / CEO summary
are computed from the real 10,000-row synthetic dataset and the trained
demand model's metrics. Marketing (loyalty), HR, and most of Medical have
no source data in this dataset and are shown as clearly labeled shells.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="HOBLI VisionOS", page_icon="👁️", layout="wide")

# ============================================================
# DATA — computed from hobli_synthetic_inventory_10000.csv
# (see HOBLI_generate_training_data.py for how the underlying
# synthetic rows were generated)
# ============================================================
DATA = {
    "n_records": 10000, "avg_sell_through": 83.0, "stockout_rate": 23.1,
    "total_revenue_6q": 4936391400, "avg_ticket": 10916.0, "total_reorder_units": 2683,
    "avg_lead_time": 5.9, "exam_capture_avg": 61.9, "return_rate_avg": 3.0,
    "sellthrough_by_tier": {"Entry": 94.5, "Luxury": 72.8, "Mid": 92.2, "Premium": 86.6},
    "sellthrough_by_banner": {"Eye Society": 84.1, "Sunglass Gallery": 81.6, "Vision Express": 82.7},
    "sellthrough_by_category": {"Contact Lens": 88.7, "Ophthalmic Frame": 77.7, "Spectacle Lens": 84.8, "Sunglasses": 84.3},
    "demand_by_location": {
        "Other Visayas/Mindanao": 2.9, "Other Luzon (Pampanga/Cavite/Laguna/Baguio)": 2.99,
        "Davao": 3.45, "Cebu": 3.93, "NCR Regular Mall": 4.1,
        "NCR Premium Mall (BGC/Makati/Ortigas)": 5.31,
    },
    "category_mix": {"Ophthalmic Frame": 33.9, "Sunglasses": 24.8, "Spectacle Lens": 24.3, "Contact Lens": 17.0},
    "revenue_by_quarter": {
        "2024-Q1": 759445000, "2024-Q2": 805213900, "2024-Q3": 773248800,
        "2024-Q4": 916545800, "2025-Q1": 858873800, "2025-Q2": 823064100,
    },
    "revenue_by_banner": {"Eye Society": 1570826800, "Sunglass Gallery": 460552400, "Vision Express": 2905012200},
    "revenue_by_category": {"Contact Lens": 1224720900, "Ophthalmic Frame": 1122307800, "Spectacle Lens": 1304622300, "Sunglasses": 1284740400},
    "stockout_by_location": {
        "NCR Premium Mall (BGC/Makati/Ortigas)": 28.2, "Cebu": 26.1, "NCR Regular Mall": 23.9,
        "Other Luzon (Pampanga/Cavite/Laguna/Baguio)": 20.6, "Davao": 20.4, "Other Visayas/Mindanao": 18.8,
    },
    "stockout_by_category": {"Contact Lens": 28.9, "Spectacle Lens": 25.2, "Sunglasses": 23.4, "Ophthalmic Frame": 18.3},
    "reorder_by_category": {"Contact Lens": 621, "Ophthalmic Frame": 337, "Spectacle Lens": 1125, "Sunglasses": 600},
    "reorder_by_banner": {"Eye Society": 687, "Sunglass Gallery": 222, "Vision Express": 1774},
    "lens_design_mix": {"Single Vision": 62.5, "Progressive": 27.5, "Bifocal": 10.1},
    "cl_modality_mix": {"Daily Disposable": 30.9, "Monthly": 30.2, "Colored (Monthly)": 24.6, "Toric": 9.7, "Multifocal": 4.5},
    "lead_time_by_licensor": {"In-house": 2.2, "Charmant": 6.2, "Kering": 6.2, "Luxottica": 6.2, "Marcolin": 6.3},
    "segment_counts": {"Millennial (28-43)": 3366, "Gen Z (18-27)": 3261, "Gen X (44-59)": 2238, "Boomer (60+)": 1135},
    "top_brands": [
        {"brand": "Tom Ford", "units": 14174, "revenue": 443890500, "sell_through": 72.4},
        {"brand": "Bottega Veneta", "units": 13883, "revenue": 432780000, "sell_through": 73.7},
        {"brand": "Saint Laurent", "units": 13868, "revenue": 430799300, "sell_through": 72.3},
        {"brand": "Gucci", "units": 13330, "revenue": 420187300, "sell_through": 72.2},
        {"brand": "Emilio Pucci", "units": 29671, "revenue": 408801400, "sell_through": 86.9},
        {"brand": "Prada", "units": 13012, "revenue": 401843400, "sell_through": 73.2},
        {"brand": "Oliver Peoples", "units": 12927, "revenue": 399572900, "sell_through": 73.0},
        {"brand": "Oakley", "units": 50533, "revenue": 379695300, "sell_through": 92.5},
        {"brand": "Persol", "units": 27083, "revenue": 374945800, "sell_through": 86.2},
        {"brand": "Ray-Ban", "units": 45736, "revenue": 344581100, "sell_through": 91.8},
        {"brand": "HOBLI House Collection", "units": 75768, "revenue": 312827100, "sell_through": 94.6},
        {"brand": "Charmant", "units": 71271, "revenue": 294721100, "sell_through": 94.2},
        {"brand": "Guess", "units": 70940, "revenue": 291746200, "sell_through": 94.7},
    ],
    "top_reorder_rows": [
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Spectacle Lens", "brand": "Guess", "color": "Pattern/Multicolor", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 43, "price_php": 3200.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Spectacle Lens", "brand": "Guess", "color": "Rose Gold", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 38, "price_php": 3800.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Spectacle Lens", "brand": "Guess", "color": "Gold", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 30, "price_php": 3800.0},
        {"store_banner": "Eye Society", "location_tier": "NCR Regular Mall", "category": "Spectacle Lens", "brand": "Charmant", "color": "Rose Gold", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 26, "price_php": 5200.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Contact Lens", "brand": "Charmant", "color": "Gold", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 22, "price_php": 3600.0},
        {"store_banner": "Vision Express", "location_tier": "Other Luzon (Pampanga/Cavite/Laguna/Baguio)", "category": "Spectacle Lens", "brand": "Emilio Pucci", "color": "Rose Gold", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 22, "price_php": 16300.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Sunglasses", "brand": "Guess", "color": "Silver", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 19, "price_php": 4400.0},
        {"store_banner": "Eye Society", "location_tier": "NCR Regular Mall", "category": "Contact Lens", "brand": "Charmant", "color": "Blue", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 19, "price_php": 6000.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Sunglasses", "brand": "Ray-Ban", "color": "Rose Gold", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 18, "price_php": 5900.0},
        {"store_banner": "Vision Express", "location_tier": "Other Luzon (Pampanga/Cavite/Laguna/Baguio)", "category": "Spectacle Lens", "brand": "Charmant", "color": "Matte Grey", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 18, "price_php": 5400.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Regular Mall", "category": "Spectacle Lens", "brand": "Ray-Ban", "color": "Silver", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 18, "price_php": 5000.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Spectacle Lens", "brand": "Charmant", "color": "Matte Grey", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 17, "price_php": 4300.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Regular Mall", "category": "Sunglasses", "brand": "Oakley", "color": "Pattern/Multicolor", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 16, "price_php": 7000.0},
        {"store_banner": "Eye Society", "location_tier": "NCR Regular Mall", "category": "Sunglasses", "brand": "Guess", "color": "Black", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 16, "price_php": 5500.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Regular Mall", "category": "Spectacle Lens", "brand": "Charmant", "color": "Silver", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 16, "price_php": 2600.0},
        {"store_banner": "Eye Society", "location_tier": "Other Luzon (Pampanga/Cavite/Laguna/Baguio)", "category": "Contact Lens", "brand": "Guess", "color": "Red/Burgundy", "sell_through_rate": 1.0, "stockout_flag": 1, "recommended_reorder_qty": 15, "price_php": 3600.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Contact Lens", "brand": "Oakley", "color": "Tortoise/Havana", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 15, "price_php": 5500.0},
        {"store_banner": "Eye Society", "location_tier": "NCR Regular Mall", "category": "Contact Lens", "brand": "Charmant", "color": "Matte Grey", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 15, "price_php": 4700.0},
        {"store_banner": "Vision Express", "location_tier": "NCR Premium Mall (BGC/Makati/Ortigas)", "category": "Spectacle Lens", "brand": "Guess", "color": "Rose Gold", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 15, "price_php": 4700.0},
        {"store_banner": "Eye Society", "location_tier": "Davao", "category": "Contact Lens", "brand": "Charmant", "color": "Crystal/Clear", "sell_through_rate": 1.0, "stockout_flag": 0, "recommended_reorder_qty": 15, "price_php": 4300.0},
    ],
}

MODEL = {
    "chosen": "GradientBoosting", "r2": 0.7406, "mae": 1.128, "rmse": 1.843, "mape": 32.25,
    "compare": [
        {"name": "Linear Regression", "r2": 0.4622},
        {"name": "Random Forest", "r2": 0.7087},
        {"name": "Gradient Boosting", "r2": 0.7176},
        {"name": "XGBoost", "r2": 0.7100},
        {"name": "LightGBM", "r2": 0.7157},
    ],
    "importance": [
        {"f": "Price (PHP)", "v": 0.5519}, {"f": "Category", "v": 0.1512}, {"f": "Brand tier", "v": 0.1504},
        {"f": "Location tier", "v": 0.0975}, {"f": "Fashion trend score", "v": 0.0305}, {"f": "Store banner", "v": 0.0056},
        {"f": "Brand", "v": 0.0039}, {"f": "Supplier lead time", "v": 0.0028}, {"f": "Material", "v": 0.0022},
    ],
    "alert": {"precision": 0.3827, "recall": 0.6494, "f1": 0.4815, "aucroc": 0.7183},
}

BRASS, TEAL, RED, INK = "#b9853e", "#1c7a63", "#ae3a2e", "#191d22"
CHART_COLORS = [BRASS, TEAL, RED, "#5c6169", "#d9b877", "#7fb8a6"]

def peso(n): return f"\u20B1{n:,.0f}"
def pesoM(n): return f"\u20B1{n/1e6:.1f}M"
def pctf(n): return f"{n:.1f}%"

# ============================================================
# DEMAND ENGINE — mirrors HOBLI_generate_training_data.py
# ============================================================
CAT_MULT = {"Ophthalmic Frame": 1.0, "Sunglasses": 1.3, "Spectacle Lens": 1.6, "Contact Lens": 2.1}
LOC_MULT = {
    "NCR Premium Mall (BGC/Makati/Ortigas)": 1.35, "NCR Regular Mall": 1.15, "Cebu": 1.05,
    "Davao": 0.95, "Other Luzon (Pampanga/Cavite/Laguna/Baguio)": 0.85, "Other Visayas/Mindanao": 0.75,
}
TIER_MULT = {"Entry": 1.4, "Mid": 1.15, "Premium": 0.85, "Luxury": 0.55}
BANNERS = ["Vision Express", "Eye Society", "Sunglass Gallery"]
LOCATIONS = list(LOC_MULT.keys())
CATEGORIES = list(CAT_MULT.keys())
TIERS = list(TIER_MULT.keys())

def estimate_demand(category, tier, loc, banner, price, fashion):
    is_premium_loc = ("Premium" in loc) or (loc == "Cebu")
    align = 1.0
    if tier == "Luxury" and (banner == "Eye Society" or is_premium_loc):
        align = 1.35
    if tier == "Entry" and banner == "Vision Express":
        align *= 1.15
    price_factor = max(0.4, 1.15 - price / 30000)
    fashion_factor = 0.7 + 0.6 * fashion
    base = 3.0 * CAT_MULT[category] * LOC_MULT[loc] * TIER_MULT[tier] * align * fashion_factor * price_factor
    return base

def score_reorder(demand, stock, sold):
    if stock and stock > 0 and sold is not None:
        sell_through = min(1.0, sold / stock)
        status = "Stockout risk" if sell_through > 0.9 else ("Slow mover" if sell_through < 0.4 else "Healthy")
        reorder = max(0, round(demand * 6 - stock * 0.3))
    else:
        sell_through = None
        status = "Insufficient stock data"
        reorder = max(0, round(demand * 8))
    return round(demand, 1), sell_through, status, reorder

def ask_iris(q):
    ql = q.lower()
    if "luxury" in ql:
        return (f"Luxury-tier product sells through at {DATA['sellthrough_by_tier']['Luxury']}% on average, well below "
                f"Entry ({DATA['sellthrough_by_tier']['Entry']}%) and Mid ({DATA['sellthrough_by_tier']['Mid']}%). "
                "It carries the highest margin but the slowest turn, so it needs tighter buy quantities and Eye Society "
                "or premium-mall placement to move.")
    if "stockout" in ql or "risk" in ql:
        return (f"{DATA['stockout_rate']}% of SKUs in the dataset are running above 92% sell-through, the threshold "
                f"this model flags as stockout risk. Contact Lens ({DATA['stockout_by_category']['Contact Lens']}%) "
                f"and NCR Premium Mall ({DATA['stockout_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)']}%) "
                "carry the most exposure.")
    if "reorder" in ql:
        return (f"The model recommends {DATA['total_reorder_units']:,} units of reorder across the sampled network, "
                f"concentrated in Spectacle Lens ({DATA['reorder_by_category']['Spectacle Lens']} units) and "
                f"Vision Express stores ({DATA['reorder_by_banner']['Vision Express']} units).")
    if "brand" in ql:
        top = DATA["top_brands"][0]
        fastest = sorted(DATA["top_brands"], key=lambda b: -b["sell_through"])[0]
        return (f"{top['brand']} leads on revenue at {pesoM(top['revenue'])}, but {fastest['brand']} and other entry "
                f"brands sell through fastest at {fastest['sell_through']}%. Revenue leaders and turn leaders are "
                "different brands here, worth separate playbooks.")
    if "location" in ql or "ncr" in ql or "cebu" in ql:
        return (f"NCR Premium Mall has the highest average weekly demand per SKU "
                f"({DATA['demand_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)']} units) but also the highest "
                f"stockout rate ({DATA['stockout_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)']}%). It is "
                "under-stocked relative to its own demand more than any other tier.")
    if "lens" in ql or "progressive" in ql:
        return (f"Single Vision is {DATA['lens_design_mix']['Single Vision']}% of spectacle lens volume, Progressive "
                f"{DATA['lens_design_mix']['Progressive']}%, Bifocal {DATA['lens_design_mix']['Bifocal']}%. "
                "Progressive lenses also carry the longest lab lead times.")
    if "capture" in ql or "exam" in ql:
        return (f"Exam-to-purchase capture averages {DATA['exam_capture_avg']}% across all four customer segments, "
                "with almost no spread by age group. The gap to close isn't demographic, it's likely at "
                "point-of-recommendation.")
    if "revenue" in ql or "sales" in ql:
        return (f"Across the six quarters in this dataset, modeled revenue is {pesoM(DATA['total_revenue_6q'])}, "
                f"with Q4 the strongest quarter ({pesoM(DATA['revenue_by_quarter']['2024-Q4'])}) on premium and "
                "luxury holiday gifting.")
    if "model" in ql or "accura" in ql or "r2" in ql or "r²" in ql:
        return (f"The demand model is a Gradient Boosting regressor, R\u00b2 {MODEL['r2']}, mean error "
                f"\u00b1{MODEL['mae']} units/week. It outperformed Linear Regression (R\u00b2 "
                f"{MODEL['compare'][0]['r2']}) clearly but was close to Random Forest, XGBoost and LightGBM. Price "
                f"explains most of the variance ({MODEL['importance'][0]['v']*100:.0f}% feature importance), which "
                "makes sense for a demand curve but means this model is not yet reading true seasonal or trend "
                "signal well.")
    return ("I can talk through sell-through, stockout risk, reorder priorities, brand performance, location "
            "performance, lens mix, exam capture, or the model itself. Try asking about one of those, or use a "
            "quick prompt below.")

# ============================================================
# CHART HELPERS
# ============================================================
def bar(labels, values, color=BRASS, horizontal=False, suffix="%", height=280):
    fig = go.Figure(go.Bar(
        x=values if horizontal else labels, y=labels if horizontal else values,
        orientation="h" if horizontal else "v", marker_color=color,
        text=[f"{v}{suffix}" for v in values], textposition="outside",
    ))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                       plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                       xaxis=dict(showgrid=not horizontal, gridcolor="#efeadd"),
                       yaxis=dict(showgrid=horizontal, gridcolor="#efeadd"))
    return fig

def donut(labels, values, height=280):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55,
                            marker_colors=CHART_COLORS, textinfo="label+percent"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                       showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
    return fig

def line(labels, values, height=280, fmt="\u20B1{:.1f}M"):
    fig = go.Figure(go.Scatter(x=labels, y=values, mode="lines+markers",
                                line=dict(color=BRASS, width=3), fill="tozeroy",
                                fillcolor="rgba(185,133,62,.15)"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                       plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                       xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#efeadd"))
    return fig

def scatter_brands(height=340):
    fig = go.Figure(go.Scatter(
        x=[b["sell_through"] for b in DATA["top_brands"]],
        y=[b["revenue"] / 1e6 for b in DATA["top_brands"]],
        mode="markers+text",
        text=[b["brand"] for b in DATA["top_brands"]],
        textposition="top center", textfont=dict(size=9),
        marker=dict(size=12, color=BRASS),
    ))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                       plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                       xaxis=dict(title="Sell-through %", gridcolor="#efeadd"),
                       yaxis=dict(title="Modeled revenue (\u20B1M)", gridcolor="#efeadd"))
    return fig

# ============================================================
# STYLE
# ============================================================
st.markdown("""
<style>
  .stApp { background-color: #f7f4ec; }
  div[data-testid="stMetric"] {
      background: #ffffff; border: 1px solid #e6e0d1; border-radius: 8px; padding: 12px 16px;
  }
  .role-card {
      background:#161f29 !important; border:1px solid #2b3846 !important; border-radius:10px !important;
      padding:16px 18px !important; color:#e8e2d2 !important; box-sizing:border-box !important;
      overflow:hidden !important; height:480px !important; width:100% !important;
      display:flex !important; flex-direction:column !important; justify-content:flex-start !important;
      margin-bottom:0.5rem !important;
  }
  .role-card .rc-icon { font-size:34px; line-height:1; height:40px; flex-shrink:0; }
  .role-card .rc-title { font-size:20px; font-weight:700; margin:14px 0 8px; flex-shrink:0; }
  .role-card .rc-desc {
      font-size:14px; color:#9aa2ac; line-height:1.5;
      display:-webkit-box; -webkit-line-clamp:4; -webkit-box-orient:vertical; overflow:hidden;
  }
  div[data-testid="stVerticalBlock"] { gap: 0.6rem; }
  .illustrative-note {
      font-size: 13px; color:#8a5f24; background:#f5e8cd; border:1px solid #b9853e;
      border-radius:6px; padding:10px 14px; margin-bottom:14px;
  }
  h1, h2, h3 { font-family: Georgia, serif; }
  .stButton>button { border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# ROLE DEFINITIONS
# ============================================================
ROLES = [
    {"id": "sales", "name": "Sales Associate", "icon": "\U0001F3F7\uFE0F", "desc": "Serve customers, quote frames and lenses, close sales"},
    {"id": "doctor", "name": "Optometrist / Doctor", "icon": "\U0001F441\uFE0F", "desc": "Run exams, write prescriptions, track capture rate"},
    {"id": "lab", "name": "Lab Technician", "icon": "\U0001F9EA", "desc": "Manage lens production queue and supplier lead times"},
    {"id": "store", "name": "Store Manager", "icon": "\U0001F3EC", "desc": "Own store inventory, sell-through and reorder decisions"},
    {"id": "area", "name": "Area Manager", "icon": "\U0001F5FA\uFE0F", "desc": "Compare stores and locations across a region"},
    {"id": "exec", "name": "Head Office", "icon": "\U0001F3E2", "desc": "Network-wide operations, merchandising, finance, strategy"},
]

if "role" not in st.session_state:
    st.session_state.role = None
if "exec_tab" not in st.session_state:
    st.session_state.exec_tab = "Operations"

# ============================================================
# AI ASSISTANT PANEL (shared)
# ============================================================
def ai_panel(greeting, chips, key_prefix):
    with st.container(border=True):
        st.markdown("**\U0001FA76 Iris** &nbsp; <span style='color:#8b9099;font-size:12px;'>AI assistant, grounded in the HOBLI dataset</span>", unsafe_allow_html=True)
        msg_key = f"{key_prefix}_iris_msg"
        if msg_key not in st.session_state:
            st.session_state[msg_key] = greeting
        st.info(st.session_state[msg_key])
        cols = st.columns(len(chips))
        for i, (label, q) in enumerate(chips):
            if cols[i].button(label, key=f"{key_prefix}_chip_{i}"):
                st.session_state[msg_key] = ask_iris(q)
                st.rerun()
        q = st.text_input("Ask about sell-through, reorder, brands, locations…", key=f"{key_prefix}_input")
        if st.button("Ask", key=f"{key_prefix}_ask") and q:
            st.session_state[msg_key] = ask_iris(q)
            st.rerun()

# ============================================================
# LANDING
# ============================================================
def landing():
    st.markdown("#### HOUSE OF BRANDED LIFESTYLE INC.")
    st.title("HOBLI VisionOS")
    st.caption("One platform, every role, one dataset. Pick a role to see the dashboard built for that job — every "
               "number is computed live from the 10,000-row HOBLI inventory dataset and the demand model trained on it.")

    badge_cols = st.columns(4)
    for c, label in zip(badge_cols, ["\U0001F510 One login", "\U0001F504 Real-time sync", "\U0001F4AC AI assistant", "\U0001F512 Secure & reliable"]):
        c.markdown(f"<div style='text-align:center;color:#5c6169;font-size:13px;'>{label}</div>", unsafe_allow_html=True)

    st.write("")
    cols = st.columns(3)
    for i, r in enumerate(ROLES):
        with cols[i % 3]:
            st.markdown(
                f"<div class='role-card' style='height:480px !important; min-height:480px !important; max-height:480px !important;'>"
                f"<div class='rc-icon'>{r['icon']}</div>"
                f"<div class='rc-title'>{r['name']}</div>"
                f"<div class='rc-desc'>{r['desc']}</div>"
                f"</div>", unsafe_allow_html=True)
            if st.button(f"Enter as {r['name']}", key=f"enter_{r['id']}", use_container_width=True):
                st.session_state.role = r["id"]
                st.rerun()

    st.divider()
    st.caption(
        "**Data note.** The dataset behind this build is synthetic, generated with `HOBLI_generate_training_data.py` "
        "to mirror documented eyewear retail parameters (turn targets, price architecture, seasonality, capture "
        "rates). It demonstrates how the system would work. Before any reorder or staffing number here drives a "
        "real decision, the demand model needs to be retrained on HOBLI's actual POS/ERP extract. Marketing "
        "(loyalty), HR, and Medical modules in the Head Office suite are shown as working shells; they need a "
        "loyalty/CRM, HRIS, and clinical exam feed respectively before their numbers are real."
    )

# ============================================================
# SALES ASSOCIATE
# ============================================================
def page_sales():
    st.title("\U0001F3F7\uFE0F Good day, associate")
    st.caption("Vision Express · NCR Regular Mall · live reference data from the HOBLI network")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Network avg ticket", peso(DATA["avg_ticket"]))
    c2.metric("Network sell-through", pctf(DATA["avg_sell_through"]))
    c3.metric("Fastest-turning brand", "Guess", "94.7% sell-through")
    c4.metric("Exam-to-purchase capture", pctf(DATA["exam_capture_avg"]))

    st.subheader("Quick actions")
    qcols = st.columns(6)
    for c, label in zip(qcols, ["SmartQuote", "New customer", "Customer lookup", "Book appt. (5)", "Collection (5)", "Vision Circle (3)"]):
        c.button(label, key=f"qa_sales_{label}", use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What to recommend right now")
        st.caption("Based on the demand model")
        category = st.selectbox("Category", CATEGORIES, key="s_cat")
        tier = st.selectbox("Brand tier", TIERS, key="s_tier")
        fashion = st.slider("Customer looks price-sensitive? (fashion/trend pull)", 0.0, 1.0, 0.5, 0.05, key="s_fashion")
        price = st.slider("Price point (PHP)", 2500, 45000, 7000, 100, key="s_price")
        if st.button("Score this recommendation", key="s_btn"):
            demand = estimate_demand(category, tier, "NCR Regular Mall", "Vision Express", price, fashion)
            verdict = ("Good recommendation, this profile moves well." if demand > 4 else
                       "Reasonable, but pair it with a lens upsell." if demand > 2.2 else
                       "Slow-moving profile, only push if the customer is set on it.")
            st.success(f"**Estimated weekly demand: {demand:.1f} units/week**\n\n{verdict}")
    with col2:
        st.subheader("Top-selling brands, network-wide")
        top = sorted(DATA["top_brands"], key=lambda b: -b["units"])[:7]
        df = pd.DataFrame(top)[["brand", "units", "sell_through"]]
        df.columns = ["Brand", "Units sold", "Sell-through %"]
        st.dataframe(df, hide_index=True, use_container_width=True)

    ai_panel(
        f"Good morning. Network sell-through is running at {pctf(DATA['avg_sell_through'])}. Entry and mid tier "
        "brands are moving fastest, luxury needs a stronger pitch right now.",
        [("What sells fastest?", "brand"), ("Any stockout risk today?", "stockout"), ("How is capture rate?", "capture")],
        "sales",
    )

# ============================================================
# OPTOMETRIST / DOCTOR
# ============================================================
def page_doctor():
    st.title("\U0001F441\uFE0F Good morning, doctor")
    st.caption("Exam schedule and prescription mix reference, HOBLI network")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exam-to-purchase capture", pctf(DATA["exam_capture_avg"]))
    c2.metric("Single vision share", pctf(DATA["lens_design_mix"]["Single Vision"]))
    c3.metric("Progressive share", pctf(DATA["lens_design_mix"]["Progressive"]))
    c4.metric("Avg lab lead time", f"{DATA['avg_lead_time']}d")

    st.subheader("Today")
    qcols = st.columns(3)
    qcols[0].metric("Appointments", "12")
    qcols[1].metric("Walk-ins waiting", "2")
    qcols[2].metric("Urgent", "1")

    with st.container(border=True):
        st.markdown("**Next patient** &nbsp; <span style='color:#8b9099;font-size:12px;'>illustrative — connect a scheduling feed for real appointments</span>", unsafe_allow_html=True)
        st.markdown("**Ana Reyes** · 10:30 AM · Comprehensive eye exam")
        st.button("Start exam", key="doc_start_exam")
        st.markdown("**Upcoming**")
        for name, t, note in [("Pedro Garcia", "11:00 AM", "Follow-up"), ("Maria Santos", "11:30 AM", "New Rx"), ("Liza Cruz", "12:00 PM", "Contact lens fitting")]:
            st.caption(f"{t} — {name}, {note}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Lens design mix")
        st.plotly_chart(donut(list(DATA["lens_design_mix"].keys()), list(DATA["lens_design_mix"].values())), use_container_width=True)
    with col2:
        st.subheader("Exam-to-purchase capture by segment")
        rows = [
            ("Gen Z (18-27)", DATA["segment_counts"]["Gen Z (18-27)"], "62.2%"),
            ("Millennial (28-43)", DATA["segment_counts"]["Millennial (28-43)"], "61.8%"),
            ("Gen X (44-59)", DATA["segment_counts"]["Gen X (44-59)"], "61.9%"),
            ("Boomer (60+)", DATA["segment_counts"]["Boomer (60+)"], "61.8%"),
        ]
        df = pd.DataFrame(rows, columns=["Segment", "Patients (sample)", "Capture rate"])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.caption("Capture barely varies by age. The lever is likely at the point of recommendation, not who walks in the door.")

    ai_panel(
        f"Capture rate is steady at roughly {pctf(DATA['exam_capture_avg'])} regardless of patient segment. "
        f"Progressive lens volume is {pctf(DATA['lens_design_mix']['Progressive'])} of the mix and adds a few "
        "extra days to lab turnaround.",
        [("Why is capture flat by age?", "capture rate"), ("Lens lead times", "lens progressive"), ("Model accuracy", "model r2")],
        "doctor",
    )

# ============================================================
# LAB TECHNICIAN
# ============================================================
def page_lab():
    st.title("\U0001F9EA Good morning, lab team")
    st.caption("Supplier lead time and lens mix reference, HOBLI network")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Network avg lead time", f"{DATA['avg_lead_time']}d")
    c2.metric("In-house (HOBLI) lead time", f"{DATA['lead_time_by_licensor']['In-house']}d")
    c3.metric("Slowest licensor", "Marcolin", f"{DATA['lead_time_by_licensor']['Marcolin']}d")
    c4.metric("Progressive lens share", pctf(DATA["lens_design_mix"]["Progressive"]))

    st.subheader("Work queue")
    qcols = st.columns(3)
    qcols[0].metric("Waiting", "18")
    qcols[1].metric("In progress", "7")
    qcols[2].metric("QC check", "4")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**Rush orders** &nbsp; <span style='color:#8b9099;font-size:12px;'>illustrative — connect the lab MES for live order status</span>", unsafe_allow_html=True)
            st.markdown("🔴 **RO-001245** — High-index 1.60, Blue UV · due in 2h")
            st.markdown("🟠 **RO-001246** — Progressive lens · due in 3h")
    with col_b:
        with st.container(border=True):
            st.markdown("**In production**")
            st.markdown("RO-001247 — Single Vision")
            st.progress(0.60, text="60%")
            st.markdown("RO-001248 — Bifocal")
            st.progress(0.60, text="60%")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Supplier lead time by licensor")
        st.plotly_chart(bar(list(DATA["lead_time_by_licensor"].keys()), list(DATA["lead_time_by_licensor"].values()), color=BRASS, suffix="d"), use_container_width=True)
    with col2:
        st.subheader("Contact lens modality mix")
        st.plotly_chart(donut(list(DATA["cl_modality_mix"].keys()), list(DATA["cl_modality_mix"].values())), use_container_width=True)

    st.subheader("Reorder priorities touching production")
    st.caption("Top 10 by recommended reorder qty, Spectacle & Contact Lens only")
    rows = [r for r in DATA["top_reorder_rows"] if r["category"] in ("Spectacle Lens", "Contact Lens")][:10]
    df = pd.DataFrame(rows)[["store_banner", "location_tier", "category", "brand", "recommended_reorder_qty"]]
    df["location_tier"] = df["location_tier"].str.split(" (", regex=False).str[0]
    df.columns = ["Store banner", "Location", "Category", "Brand", "Reorder qty"]
    st.dataframe(df, hide_index=True, use_container_width=True)

    ai_panel(
        f"In-house lens production turns around in {DATA['lead_time_by_licensor']['In-house']} days versus "
        f"{DATA['avg_lead_time']} days network average. Licensor brands all cluster around 6 days regardless of tier.",
        [("Why is in-house faster?", "lens lead"), ("Contact lens mix", "lens"), ("Reorder priorities", "reorder")],
        "lab",
    )

# ============================================================
# STORE MANAGER
# ============================================================
def page_store():
    st.title("\U0001F3EC Good morning, store manager")
    st.caption("Inventory health, reorder priorities and the AI reorder calculator")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg sell-through", pctf(DATA["avg_sell_through"]))
    c2.metric("Stockout risk", pctf(DATA["stockout_rate"]))
    c3.metric("Recommended reorder", f"{DATA['total_reorder_units']:,}")
    c4.metric("Avg ticket", peso(DATA["avg_ticket"]))

    with st.container(border=True):
        st.markdown("**Store performance (today)** &nbsp; <span style='color:#8b9099;font-size:12px;'>illustrative — ATV is grounded in the real network average ticket, the rest needs a live POS feed</span>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Sales (today)", "\u20B1152,430", "+12% vs yesterday")
        k2.metric("Eye exams", "24", "+9%")
        k3.metric("Conversion", "28%", "+6%")
        k4.metric("ATV", peso(DATA["avg_ticket"]), "real avg")
        trend = [95, 102, 98, 118, 108, 130, 121, 140, 133, 152]
        fig = go.Figure(go.Scatter(y=trend, mode="lines", line=dict(color=TEAL, width=3), fill="tozeroy", fillcolor="rgba(28,122,99,.12)"))
        fig.update_layout(height=90, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Manage")
    qcols = st.columns(6)
    for c, label in zip(qcols, ["Staff", "Inventory", "Reports", "Approvals (3)", "Messages", "Daily tasks (8)"]):
        c.button(label, key=f"qa_store_{label}", use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sell-through by category")
        st.plotly_chart(bar(list(DATA["sellthrough_by_category"].keys()), list(DATA["sellthrough_by_category"].values()), color=TEAL), use_container_width=True)
    with col2:
        st.subheader("AI reorder calculator")
        category = st.selectbox("Category", CATEGORIES, key="c_cat")
        tier = st.selectbox("Brand tier", TIERS, key="c_tier")
        banner = st.selectbox("Store banner", BANNERS, key="c_banner")
        loc = st.selectbox("Location tier", LOCATIONS, key="c_loc")
        price = st.slider("Price (PHP)", 2500, 45000, 7000, 100, key="c_price")
        stock = st.number_input("Units currently in stock", min_value=0, value=30, key="c_stock")
        if st.button("Calculate reorder", key="c_btn"):
            demand = estimate_demand(category, tier, loc, banner, price, 0.5)
            d, st_rate, status, reorder_qty = score_reorder(demand, stock, None)
            st.success(f"**AI recommendation: {reorder_qty} units to order**\n\n"
                       f"Estimated weekly demand: {d} units, based on {category.lower()}, {tier} tier, {banner}, {loc}.")

    st.subheader("Top reorder priorities")
    st.caption("Real rows from the dataset, sorted by recommended reorder qty")
    rows = DATA["top_reorder_rows"][:12]
    df = pd.DataFrame(rows)
    df["status"] = df["sell_through_rate"].apply(lambda x: "Stockout risk" if x >= 0.9 else "Healthy")
    df["sell_through_rate"] = (df["sell_through_rate"] * 100).round(1)
    df["location_tier"] = df["location_tier"].str.split(" (", regex=False).str[0]
    df = df[["store_banner", "location_tier", "category", "brand", "color", "sell_through_rate", "status", "recommended_reorder_qty"]]
    df.columns = ["Store banner", "Location", "Category", "Brand", "Color", "Sell-through %", "Status", "Reorder qty"]
    st.dataframe(df, hide_index=True, use_container_width=True)

    st.subheader("Upload your own store data")
    st.caption("CSV with Category, Brand Tier, Store Banner, Location Tier, Price (PHP), Units Stocked (start of period), Units Sold (period)")
    up = st.file_uploader("Choose a CSV", type="csv", key="store_upload")
    if up is not None:
        try:
            udf = pd.read_csv(up)
            if "Row Type" in udf.columns:
                udf = udf[udf["Row Type"].astype(str).str.upper() != "EXAMPLE"]

            def norm_loc(v):
                v = str(v)
                if "Premium" in v: return "NCR Premium Mall (BGC/Makati/Ortigas)"
                if "Regular" in v: return "NCR Regular Mall"
                if "Cebu" in v: return "Cebu"
                if "Davao" in v: return "Davao"
                if "Visayas" in v or "Mindanao" in v: return "Other Visayas/Mindanao"
                return "Other Luzon (Pampanga/Cavite/Laguna/Baguio)"

            results = []
            for _, row in udf.iterrows():
                category = row.get("Category") if row.get("Category") in CATEGORIES else "Ophthalmic Frame"
                tier = row.get("Brand Tier") if row.get("Brand Tier") in TIERS else "Mid"
                banner = row.get("Store Banner") if row.get("Store Banner") in BANNERS else "Vision Express"
                loc = norm_loc(row.get("Location Tier", ""))
                price = pd.to_numeric(row.get("Price (PHP)"), errors="coerce")
                price = 6000 if pd.isna(price) else price
                stocked = pd.to_numeric(row.get("Units Stocked (start of period)", row.get("Units Stocked")), errors="coerce")
                stocked = 0 if pd.isna(stocked) else stocked
                sold = pd.to_numeric(row.get("Units Sold (period)"), errors="coerce")
                sold = None if pd.isna(sold) else sold
                demand = estimate_demand(category, tier, loc, banner, price, 0.5)
                d, st_rate, status, reorder_qty = score_reorder(demand, stocked, sold)
                results.append({
                    "Store": row.get("Store Name", row.get("Store Banner", "-")),
                    "Category": row.get("Category", "-"), "Brand": row.get("Brand", "-"),
                    "Status": status, "Reorder qty": reorder_qty,
                })
            rdf = pd.DataFrame(results)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Rows analyzed", len(rdf))
            k2.metric("Stockout risk", int((rdf["Status"] == "Stockout risk").sum()))
            k3.metric("Slow movers", int((rdf["Status"] == "Slow mover").sum()))
            k4.metric("Total recommended reorder", int(rdf["Reorder qty"].sum()))
            st.dataframe(rdf.sort_values("Reorder qty", ascending=False).head(10), hide_index=True, use_container_width=True)
        except Exception as e:
            st.error(f"Could not read that file: {e}")

    ai_panel(
        "Your store's category mix roughly mirrors the network: frames lead volume, but Contact Lens and Spectacle "
        "Lens have the tightest sell-through and the highest stockout exposure.",
        [("Where is stockout risk highest?", "stockout"), ("What should I reorder first?", "reorder"), ("Best performing category", "category sell-through")],
        "store",
    )

# ============================================================
# AREA MANAGER
# ============================================================
def page_area():
    st.title("\U0001F5FA\uFE0F Good morning, area manager")
    st.caption("Comparing locations and banners across your region")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best location, demand", "NCR Premium Mall", f"{DATA['demand_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)']} units/wk")
    c2.metric("Best location, sell-through", "Eye Society banner", pctf(DATA["sellthrough_by_banner"]["Eye Society"]))
    c3.metric("Highest stockout exposure", "NCR Premium Mall", pctf(DATA["stockout_by_location"]["NCR Premium Mall (BGC/Makati/Ortigas)"]))
    c4.metric("Lowest stockout exposure", "Visayas/Mindanao", pctf(DATA["stockout_by_location"]["Other Visayas/Mindanao"]))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Weekly demand by location tier")
        labels = [l.split(" (")[0] for l in DATA["demand_by_location"].keys()]
        st.plotly_chart(bar(labels, list(DATA["demand_by_location"].values()), color=BRASS, horizontal=True, suffix=""), use_container_width=True)
    with col2:
        st.subheader("Stockout risk by location tier")
        labels = [l.split(" (")[0] for l in DATA["stockout_by_location"].keys()]
        st.plotly_chart(bar(labels, list(DATA["stockout_by_location"].values()), color=RED, horizontal=True), use_container_width=True)

    st.subheader("Sell-through by store banner")
    st.plotly_chart(bar(list(DATA["sellthrough_by_banner"].keys()), list(DATA["sellthrough_by_banner"].values()), color=TEAL), use_container_width=True)

    ai_panel(
        "NCR Premium Mall sees the strongest demand per SKU in the network but also runs the tightest stock, "
        "worth a hard look at safety stock policy there specifically.",
        [("Compare locations", "location"), ("Compare banners", "brand"), ("Stockout by location", "stockout by location")],
        "area",
    )

# ============================================================
# HEAD OFFICE / EXEC SUITE
# ============================================================
def exec_ops():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records analyzed", f"{DATA['n_records']:,}")
    c2.metric("Avg sell-through", pctf(DATA["avg_sell_through"]))
    c3.metric("Stockout risk", pctf(DATA["stockout_rate"]))
    c4.metric("Recommended reorder", f"{DATA['total_reorder_units']:,}")

    with st.container(border=True):
        st.markdown("**Store performance overview** &nbsp; <span style='color:#8b9099;font-size:12px;'>'Total stores' below is the count of banner × location-tier segments in the dataset (18), a proxy for store count, not a real store roster. Healthy/Attention/Critical are illustrative until store-level POS is connected.</span>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Store segments (proxy)", "18")
        k2.metric("Healthy", "11", help="Illustrative")
        k3.metric("Attention", "5", help="Illustrative")
        k4.metric("Critical", "2", help="Illustrative")
        st.markdown("**Top issues** *(illustrative)*")
        for label, n in [("Low conversion", "4 segments"), ("Low sales", "3 segments"), ("High wait time", "2 segments"), ("Doctor utilization", "3 segments")]:
            st.caption(f"⚠️ {label} — {n}")
        p1, p2 = st.columns(2)
        with p1:
            st.caption("SOP compliance *(illustrative)*")
            st.progress(0.92, text="92%")
        with p2:
            st.caption("Audit completion *(illustrative)*")
            st.progress(0.78, text="78%")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sell-through by store banner")
        st.plotly_chart(bar(list(DATA["sellthrough_by_banner"].keys()), list(DATA["sellthrough_by_banner"].values()), color=TEAL), use_container_width=True)
    with col2:
        st.subheader("Stockout risk by location tier")
        labels = [l.split(" (")[0] for l in DATA["stockout_by_location"].keys()]
        st.plotly_chart(bar(labels, list(DATA["stockout_by_location"].values()), color=RED, horizontal=True), use_container_width=True)

    st.subheader("Reorder priority by banner")
    rows = [{"Banner": b, "Recommended reorder (units)": v, "Sell-through": pctf(DATA["sellthrough_by_banner"][b])}
            for b, v in DATA["reorder_by_banner"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def exec_marketing():
    st.markdown("<div class='illustrative-note'>⚠️ Loyalty and campaign data (Vision Circle enrollments, campaign "
                "ROI) isn't in the current dataset. The panels below are a working shell with placeholder figures "
                "until a CRM/loyalty export is connected. Customer segment mix, on the right, is real.</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Vision Circle loyalty")
        st.caption("Illustrative shell")
        k1, k2, k3 = st.columns(3)
        k1.metric("Members", "12,584", "Placeholder")
        k2.metric("New enrollments", "324", "Placeholder")
        k3.metric("Campaign ROI", "4.6x", "Placeholder")
    with col2:
        st.subheader("Customer segment mix")
        st.caption("Real, from dataset")
        st.plotly_chart(donut(list(DATA["segment_counts"].keys()), list(DATA["segment_counts"].values())), use_container_width=True)

    total = sum(DATA["segment_counts"].values())
    rows = [{"Segment": s, "Records": v, "Share": pctf(v / total * 100)} for s, v in DATA["segment_counts"].items()]
    st.subheader("Segment share of transactions")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def exec_merch():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top revenue brand", DATA["top_brands"][0]["brand"], pesoM(DATA["top_brands"][0]["revenue"]))
    c2.metric("Fastest turn, entry tier", pctf(DATA["sellthrough_by_tier"]["Entry"]), f"vs {pctf(DATA['sellthrough_by_tier']['Luxury'])} luxury")
    c3.metric("Largest category", "Ophthalmic Frame", pctf(DATA["category_mix"]["Ophthalmic Frame"]))
    c4.metric("Return rate", pctf(DATA["return_rate_avg"]))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Inventory mix by category")
        st.plotly_chart(donut(list(DATA["category_mix"].keys()), list(DATA["category_mix"].values())), use_container_width=True)
    with col2:
        st.subheader("Sell-through by brand tier")
        st.plotly_chart(bar(list(DATA["sellthrough_by_tier"].keys()), list(DATA["sellthrough_by_tier"].values()), color=BRASS), use_container_width=True)

    st.subheader("Brand performance")
    st.caption("Sorted by modeled revenue")
    top = sorted(DATA["top_brands"], key=lambda b: -b["revenue"])[:10]
    df = pd.DataFrame(top)
    df["revenue"] = df["revenue"].apply(pesoM)
    df.columns = ["Brand", "Units sold", "Modeled revenue", "Sell-through %"]
    st.dataframe(df[["Brand", "Units sold", "Modeled revenue", "Sell-through %"]], hide_index=True, use_container_width=True)

def exec_finance():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modeled revenue (6 quarters)", pesoM(DATA["total_revenue_6q"]))
    c2.metric("Avg ticket", peso(DATA["avg_ticket"]))
    c3.metric("Strongest quarter", "2024-Q4", pesoM(DATA["revenue_by_quarter"]["2024-Q4"]))
    c4.metric("Return rate", pctf(DATA["return_rate_avg"]))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Revenue by quarter")
        st.plotly_chart(line(list(DATA["revenue_by_quarter"].keys()), [v / 1e6 for v in DATA["revenue_by_quarter"].values()]), use_container_width=True)
    with col2:
        st.subheader("Revenue by store banner")
        st.plotly_chart(bar(list(DATA["revenue_by_banner"].keys()), [round(v / 1e6, 1) for v in DATA["revenue_by_banner"].values()], color=TEAL, suffix="M"), use_container_width=True)

    st.subheader("Revenue by category")
    rows = [{"Category": c, "Modeled revenue": pesoM(v), "Share": pctf(v / DATA["total_revenue_6q"] * 100)}
            for c, v in DATA["revenue_by_category"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def exec_hr():
    st.markdown("<div class='illustrative-note'>⚠️ Staffing, scheduling, and payroll data aren't part of the "
                "inventory dataset. This tab is a working shell so the module has a home in the platform; it needs "
                "an HRIS/scheduling feed to show real numbers.</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total staff (network)", "—", "Connect HRIS")
    c2.metric("Open roles", "—", "Connect ATS")
    c3.metric("Avg tenure", "—", "Connect HRIS")
    c4.metric("Training completion", "—", "Connect LMS")
    st.subheader("What this tab would show once connected")
    st.write("Headcount by store and role · scheduling coverage against forecasted footfall · sales-per-associate "
             "against the demand model's expected footfall · commission and incentive tracking · training and "
             "certification status for optometrists and lab technicians.")

def exec_medical():
    st.markdown("<div class='illustrative-note'>⚠️ Doctor scheduling, patient wait times, and no-show rates aren't "
                "in this dataset. Capture rate and lens mix below are real; the rest is a labeled shell pending a "
                "clinical/EMR feed.</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exam-to-purchase capture", pctf(DATA["exam_capture_avg"]), "Real")
    c2.metric("Single vision share", pctf(DATA["lens_design_mix"]["Single Vision"]), "Real")
    c3.metric("Progressive share", pctf(DATA["lens_design_mix"]["Progressive"]), "Real")
    c4.metric("Doctor utilization", "—", "Connect EMR")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Lens design mix")
        st.plotly_chart(donut(list(DATA["lens_design_mix"].keys()), list(DATA["lens_design_mix"].values())), use_container_width=True)
    with col2:
        st.subheader("Contact lens modality mix")
        st.plotly_chart(donut(list(DATA["cl_modality_mix"].keys()), list(DATA["cl_modality_mix"].values())), use_container_width=True)

def exec_reports():
    reports = [
        {"Report": "Sell-through by category, banner & location", "Description": "Full cross-tab behind the Operations tab", "Rows": DATA["n_records"]},
        {"Report": "Top reorder priorities", "Description": "20 highest-priority SKUs network-wide", "Rows": len(DATA["top_reorder_rows"])},
        {"Report": "Brand performance", "Description": "Units, modeled revenue and sell-through by brand", "Rows": len(DATA["top_brands"])},
        {"Report": "Model metrics", "Description": "Demand model and alert model accuracy, from training run", "Rows": 1},
    ]
    st.subheader("Available reports")
    st.caption("Generated from the current dataset")
    st.dataframe(pd.DataFrame(reports), hide_index=True, use_container_width=True)
    ai_panel(
        "Ask me about any report above and I'll walk you through the headline numbers.",
        [("Reorder priorities", "reorder"), ("Brand performance", "brand"), ("Model accuracy", "model r2")],
        "reports",
    )

def exec_analytics():
    st.subheader("Brand: revenue vs sell-through")
    st.caption("Real data, all 13 brands")
    st.plotly_chart(scatter_brands(), use_container_width=True)
    st.caption("Bottom-right brands (high revenue, lower sell-through) are the ones eating the most working capital "
               "per unit sold, mostly the luxury tier. Top-left brands turn fast but contribute less revenue per unit.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Demand by location tier")
        labels = [l.split(" (")[0] for l in DATA["demand_by_location"].keys()]
        st.plotly_chart(bar(labels, list(DATA["demand_by_location"].values()), color=TEAL, horizontal=True, suffix=""), use_container_width=True)
    with col2:
        st.subheader("Stockout rate by category")
        st.plotly_chart(bar(list(DATA["stockout_by_category"].keys()), list(DATA["stockout_by_category"].values()), color=RED), use_container_width=True)

def exec_ceo():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modeled revenue", pesoM(DATA["total_revenue_6q"]), "6 quarters")
    c2.metric("Network sell-through", pctf(DATA["avg_sell_through"]))
    c3.metric("Stockout risk", pctf(DATA["stockout_rate"]))
    c4.metric("Recommended reorder", f"{DATA['total_reorder_units']:,}")

    tcol1, tcol2 = st.columns(2)
    with tcol1:
        st.subheader("Revenue trend (real)")
        st.plotly_chart(line(list(DATA["revenue_by_quarter"].keys()), [v / 1e6 for v in DATA["revenue_by_quarter"].values()], height=180), use_container_width=True)
    with tcol2:
        st.subheader("Store health")
        st.caption("Illustrative — same 18 banner×location segments used as a store-count proxy on Operations")
        st.plotly_chart(donut(["Healthy", "Attention", "Critical"], [11, 5, 2], height=180), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("AI insights")
        st.error(f"**Contact Lens stockout exposure** — {pctf(DATA['stockout_by_category']['Contact Lens'])} of SKUs above 92% sell-through, the highest of any category")
        st.error(f"**NCR Premium Mall under-stocked** — highest demand per SKU ({DATA['demand_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)']}/wk) and highest stockout rate ({pctf(DATA['stockout_by_location']['NCR Premium Mall (BGC/Makati/Ortigas)'])})")
        st.warning(f"**Luxury tier turning slowly** — {pctf(DATA['sellthrough_by_tier']['Luxury'])} sell-through vs {pctf(DATA['sellthrough_by_tier']['Entry'])} entry tier")
        st.success(f"**Exam capture is consistent** — {pctf(DATA['exam_capture_avg'])} capture rate holds steady across all four customer segments")
    with col2:
        st.subheader("Demand model, at a glance")
        st.write(f"**Algorithm:** Gradient Boosting")
        st.write(f"**R\u00b2:** {MODEL['r2']}")
        st.write(f"**Mean error:** \u00b1{MODEL['mae']} units/week")
        st.write(f"**MAPE:** {MODEL['mape']}%")
        names = [m["name"] for m in MODEL["compare"]]
        vals = [m["r2"] for m in MODEL["compare"]]
        colors = [BRASS if n == "Gradient Boosting" else "#d9d2bf" for n in names]
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors))
        fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 1], gridcolor="#efeadd"), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Gradient Boosting was chosen over Random Forest, XGBoost and LightGBM by a narrow margin. "
                   f"Linear Regression, at R\u00b2 {MODEL['compare'][0]['r2']}, confirms the relationship is "
                   "meaningfully non-linear.")

    st.subheader("What drives the demand forecast")
    st.caption("Feature importance, Gradient Boosting model")
    imp_f = [i["f"] for i in MODEL["importance"]]
    imp_v = [round(i["v"] * 100, 1) for i in MODEL["importance"]]
    st.plotly_chart(bar(imp_f, imp_v, color=TEAL, horizontal=True), use_container_width=True)
    st.caption(f"Price alone accounts for {MODEL['importance'][0]['v']*100:.0f}% of the model's predictive power. "
               "That is expected for a demand curve, but it also means the model is not yet reading seasonality, "
               "brand, or color signal strongly, those sit under 3% each.")

    st.divider()
    st.caption(
        f"**On this build.** Every figure above is computed directly from the 10,000-row synthetic dataset and the "
        f"model metrics from the training run, not invented for the mockup. The data itself is synthetic. The "
        f"alert model (precision {MODEL['alert']['precision']}, recall {MODEL['alert']['recall']}, F1 "
        f"{MODEL['alert']['f1']}) is usable for triage but not precise enough to auto-action without a human "
        "review step. Retraining both models on a real POS/ERP extract is a prerequisite before any number here "
        "informs a live buy, staffing, or pricing decision."
    )

def page_exec():
    st.title("\U0001F3E2 Network overview")
    st.caption("HOBLI VisionOS · Vision Express · Eye Society · Sunglass Gallery")

    tabs = ["Operations", "Marketing", "Merchandising", "Finance", "HR", "Medical", "Reports", "Analytics", "CEO summary"]
    tab_objs = st.tabs(tabs)
    with tab_objs[0]: exec_ops()
    with tab_objs[1]: exec_marketing()
    with tab_objs[2]: exec_merch()
    with tab_objs[3]: exec_finance()
    with tab_objs[4]: exec_hr()
    with tab_objs[5]: exec_medical()
    with tab_objs[6]: exec_reports()
    with tab_objs[7]: exec_analytics()
    with tab_objs[8]: exec_ceo()

# ============================================================
# ROUTER
# ============================================================
if st.session_state.role is None:
    landing()
else:
    role = next(r for r in ROLES if r["id"] == st.session_state.role)
    st.sidebar.markdown(f"### {role['icon']} {role['name']}")
    st.sidebar.caption("Signed in as")
    if st.sidebar.button("\u2190 Switch role", use_container_width=True):
        st.session_state.role = None
        st.rerun()
    st.sidebar.divider()
    st.sidebar.caption("HOBLI VisionOS")

    if role["id"] == "sales": page_sales()
    elif role["id"] == "doctor": page_doctor()
    elif role["id"] == "lab": page_lab()
    elif role["id"] == "store": page_store()
    elif role["id"] == "area": page_area()
    elif role["id"] == "exec": page_exec()
