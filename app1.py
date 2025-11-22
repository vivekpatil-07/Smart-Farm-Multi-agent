# app.py — Smart Farm Planning Agent (Advanced)
# Requires: streamlit, pandas, numpy, python-dotenv, groq, matplotlib
# pip install streamlit pandas numpy python-dotenv groq matplotlib

import streamlit as st
import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv
import io
import matplotlib.pyplot as plt

# Try to import Groq; if not available, we'll gracefully disable Groq features.
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except Exception:
    GROQ_AVAILABLE = False

# Load .env if present
load_dotenv()

st.set_page_config(page_title="Smart Farm Planning Agent — Advanced", layout="wide")
st.title("🌾 Smart Farm Planning Agent — Advanced")

# --------------- Simple crop DB (expandable) ---------------
CROPS = [
    {"crop":"Pearl Millet (Bajra)","season":["Kharif"],"climates":["tropical","subtropical"],"soil":["loamy","sandy"],"water":"low",
     "yield_q_per_ha":25, "cost_per_ha":15000,"seed_rate_kg_per_ha":8,"maturity_days":60, "price_per_q_default":2200},
    {"crop":"Sorghum (Jowar)","season":["Kharif","Rabi"],"climates":["tropical","subtropical"],"soil":["loamy","sandy"],"water":"low",
     "yield_q_per_ha":20, "cost_per_ha":14000,"seed_rate_kg_per_ha":10,"maturity_days":90, "price_per_q_default":2100},
    {"crop":"Pigeon Pea (Tur)","season":["Kharif"],"climates":["tropical","subtropical"],"soil":["loamy","clayey"],"water":"low",
     "yield_q_per_ha":8, "cost_per_ha":18000,"seed_rate_kg_per_ha":20,"maturity_days":150, "price_per_q_default":6000},
    {"crop":"Maize","season":["Kharif","Rabi"],"climates":["tropical","subtropical","temperate"],"soil":["loamy","sandy"],"water":"medium",
     "yield_q_per_ha":50, "cost_per_ha":30000,"seed_rate_kg_per_ha":20,"maturity_days":90, "price_per_q_default":1700},
    {"crop":"Groundnut","season":["Kharif"],"climates":["tropical","subtropical"],"soil":["sandy","loamy"],"water":"low",
     "yield_q_per_ha":18, "cost_per_ha":22000,"seed_rate_kg_per_ha":100,"maturity_days":120, "price_per_q_default":4500},
    {"crop":"Cotton","season":["Kharif"],"climates":["tropical","subtropical"],"soil":["loamy","sandy"],"water":"low",
     "yield_q_per_ha":10, "cost_per_ha":45000,"seed_rate_kg_per_ha":12,"maturity_days":150, "price_per_q_default":40000},
    {"crop":"Rice","season":["Kharif","Rabi"],"climates":["tropical","subtropical"],"soil":["clayey","loamy"],"water":"high",
     "yield_q_per_ha":40, "cost_per_ha":60000,"seed_rate_kg_per_ha":40,"maturity_days":120, "price_per_q_default":2000},
    {"crop":"Wheat","season":["Rabi"],"climates":["temperate","subtropical"],"soil":["loamy","clayey"],"water":"medium",
     "yield_q_per_ha":30, "cost_per_ha":30000,"seed_rate_kg_per_ha":125,"maturity_days":110, "price_per_q_default":2200},
    {"crop":"Potato","season":["All-season"],"climates":["temperate","subtropical"],"soil":["loamy"],"water":"medium",
     "yield_q_per_ha":250, "cost_per_ha":80000,"seed_rate_kg_per_ha":800,"maturity_days":90, "price_per_q_default":1000}
]

# Helper functions
def suitability_score(crop, season, climate, soil, water):
    s = 0.0
    s += 0.35 * (1.0 if season in crop["season"] or "All-season" in crop["season"] else 0.0)
    s += 0.25 * (1.0 if climate.lower() in [c.lower() for c in crop["climates"]] else 0.0)
    s += 0.20 * (1.0 if soil.lower() in [s_.lower() for s_ in crop["soil"]] else 0.0)
    order = {"low":0,"medium":1,"high":2}
    need = crop["water"]
    water_score = max(0, 1 - abs(order[need] - order[water]) * 0.5)
    s += 0.20 * water_score
    return round(s,3)

def estimate_profit(crop, area_acres, price_override=None):
    ha = area_acres * 0.404686  # convert acres to hectare
    yield_q = crop["yield_q_per_ha"] * ha
    price = price_override if price_override is not None else crop["price_per_q_default"]
    revenue = yield_q * price
    cost = crop["cost_per_ha"] * ha
    profit = revenue - cost
    return {
        "yield_q_total": round(yield_q,1),
        "revenue": round(revenue,2),
        "cost": round(cost,2),
        "profit": round(profit,2)
    }

def risk_index(crop, suitability):
    # simple risk heuristic: low water crops have lower drought risk
    base = 1.0 - suitability  # higher suitability means lower risk
    water_factor = {"low":0.1,"medium":0.25,"high":0.5}
    r = base + water_factor.get(crop["water"],0.25)
    # map to 0-10 (0 = no risk, 10 = highest)
    return round(min(max(r * 10,0),10),1)

def rotation_suggestions(primary_crop):
    # naive rotation: prefer legume after heavy feeder; return two-season rotation
    legume_list = ["Pigeon Pea (Tur)"]
    heavy_feeders = ["Rice","Maize","Potato"]
    if primary_crop in heavy_feeders:
        return ["Pigeon Pea (Tur)", "Sorghum (rest)"]
    if primary_crop in legume_list:
        return ["Pearl Millet (Bajra)", "Sorghum (rest)"]
    return ["Sorghum (rest)", "Groundnut"]

def seed_qty_calc(crop, area_acres):
    ha = area_acres * 0.404686
    rate = crop.get("seed_rate_kg_per_ha", 10)
    return round(rate * ha,2)

# Groq helper (optional)
def init_groq_client():
    # prefer env variable, otherwise ask user input at runtime
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        return None
    if not GROQ_AVAILABLE:
        return None
    try:
        client = Groq(api_key=key)
        return client
    except Exception:
        return None

groq_client = init_groq_client()

def groq_get_tips(crop_name, context_text):
    """
    Optional Groq call to get farmer-friendly tips.
    If Groq not available / fails, return a local fallback.
    """
    if not groq_client:
        return "Quick tips: follow best local agronomy practices — timely sowing, balanced fertilizer, and monitor pests. (Groq not configured.)"

    prompt = f"""You are an agricultural expert writing farmer-friendly tips.
Crop: {crop_name}
Context: {context_text}

Provide 4 short bullet tips (each 1 short sentence) for higher yield and low risk.
"""
    models = ["llama-3.1-8b-instant","llama-3.3-70b-versatile"]
    last_err = None
    for model in models:
        try:
            resp = groq_client.chat.completions.create(
                model=model,
                messages=[{"role":"user","content":prompt}]
            )
            # Groq returns message.content
            return resp.choices[0].message.content
        except Exception as e:
            last_err = e
            continue
    # fallback
    return "Quick tips: ensure timely sowing, maintain soil moisture, use certified seed, monitor for pests."

# -----------------------
# UI: inputs
# -----------------------
st.header("Your farm details")
col1,col2,col3 = st.columns([1,1,1])
with col1:
    season = st.selectbox("Season", ["Kharif","Rabi","Summer","Winter","All-season"])
    climate = st.selectbox("Climate", ["Tropical","Subtropical","Temperate"])
with col2:
    soil = st.selectbox("Soil Type", ["Loamy","Sandy","Clayey"])
    water = st.selectbox("Water Availability", ["low","medium","high"])
with col3:
    area = st.number_input("Farm Area (acres)", min_value=0.1, max_value=1000.0, value=1.0, step=0.1)
    st.caption("Area in acres (1 acre = 0.404686 hectares)")

st.markdown("---")
st.subheader("Optional: override local market prices (₹ per quintal)")
price_overrides = {}
cols = st.columns(3)
for i,crop in enumerate(CROPS):
    try:
        v = cols[i%3].text_input(f"{crop['crop']} price", value="", key=f"price_{i}")
        if v.strip() != "":
            price_overrides[crop["crop"]] = float(v)
    except Exception:
        pass

# Button
if st.button("Compute recommendations"):
    # compute score table
    rows = []
    for crop in CROPS:
        suit = suitability_score(crop, season, climate, soil, water)
        price_override = price_overrides.get(crop["crop"], None)
        stats = estimate_profit(crop, area, price_override)
        rsk = risk_index(crop, suit)
        seed_qty = seed_qty_calc(crop, area)
        rows.append({
            "Crop": crop["crop"],
            "Suitability": suit,
            "Expected Yield (q)": stats["yield_q_total"],
            "Expected Profit (₹)": stats["profit"],
            "Risk Index (0-10)": rsk,
            "Seed required (kg)": seed_qty,
            "Maturity (days)": crop["maturity_days"]
        })
    df = pd.DataFrame(rows).sort_values(by=["Suitability","Expected Profit (₹)"], ascending=[False,False])

    # Show top 5 table
    st.success("Top recommendations (ranked)")
    st.dataframe(df.head(6).reset_index(drop=True).round(2))

    # Chart: profit bar chart
    st.subheader("Profit comparison (top 6)")
    top6 = df.head(6).set_index("Crop")
    fig,ax = plt.subplots(figsize=(8,4))
    top6["Expected Profit (₹)"].plot.bar(ax=ax)
    ax.set_ylabel("Expected Profit (₹)")
    ax.set_title("Expected Profit by Crop for your area")
    st.pyplot(fig)

    # Details for top crop
    top_crop_name = df.iloc[0]["Crop"]
    st.markdown(f"## Best pick: **{top_crop_name}**")
    top_crop = next(c for c in CROPS if c["crop"]==top_crop_name)
    top_suit = df.iloc[0]["Suitability"]
    top_profit = df.iloc[0]["Expected Profit (₹)"]
    top_yield = df.iloc[0]["Expected Yield (q)"]
    top_risk = df.iloc[0]["Risk Index (0-10)"]
    st.write(f"Suitability score: **{top_suit}**  •  Expected profit: **₹{top_profit:,}**  •  Yield: **{top_yield} q**  •  Risk index: **{top_risk}/10**")

    # Rotation suggestions
    rotation = rotation_suggestions(top_crop_name)
    st.write("Recommended rotation (next season):", ", ".join(rotation))

    # Seed & input calculator
    seed_needed = seed_qty_calc(top_crop, area)
    st.write(f"Seed required for {area} acres: **{seed_needed} kg** (approx, check seed rate on bag label)")

    # Groq tips (optional)
    st.subheader("Farmer-friendly tips & checks")
    try:
        groq_text = groq_get_tips(top_crop_name, f"Season {season}, climate {climate}, soil {soil}, water {water}, area {area} acres")
        st.info(groq_text)
    except Exception as e:
        st.info("Quick tips: " + "Ensure timely sowing, certified seed, balanced fertilizer, monitor pests.")

    # Downloadable summary
    buf = io.StringIO()
    buf.write("Smart Farm Planning Report\n")
    buf.write("=========================\n")
    buf.write(f"Farm details: Season={season}, Climate={climate}, Soil={soil}, Water={water}, Area={area} acres\n\n")
    buf.write("Top recommendations:\n")
    for i,row in df.head(6).iterrows():
        buf.write(f"- {row['Crop']}: Suit={row['Suitability']}, Profit=₹{row['Expected Profit (₹)']}, Yield={row['Expected Yield (q)']} q, Risk={row['Risk Index (0-10)']}\n")
    buf.seek(0)
    st.download_button("📥 Download report (text)", data=buf.getvalue(), file_name="smart_farm_report.txt", mime="text/plain")

    st.success("Analysis complete. Use these results as guidance — consult local extension for final decisions.")
