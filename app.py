import streamlit as st
from groq import Groq

# --------------------------------------------------------
# Groq Setup
# --------------------------------------------------------
client = Groq(api_key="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")

SAFE_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile"
]


# --------------------------------------------------------
# Generic Agent Caller
# --------------------------------------------------------
def run_agent(system_role, task, user_prompt):

    prompt = f"""
    ROLE: {system_role}

    TASK: {task}

    USER INPUT:
    {user_prompt}

    Provide a clean, short, structured response.
    """

    last_err = None
    for m in SAFE_MODELS:
        try:
            resp = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.choices[0].message.content

        except Exception as e:
            last_err = e
            continue

    raise last_err


# --------------------------------------------------------
# Individual Multi-Agents
# --------------------------------------------------------

def crop_selection_agent(data):
    return run_agent(
        "Crop Selection Expert",
        "Analyze the farm conditions and return TOP 3 BEST crops with reasons.",
        data
    )


def profit_agent(data):
    return run_agent(
        "Agriculture Economist",
        "Estimate profit range, cost, demand and risk level for each recommended crop.",
        data
    )


def tips_agent(data):
    return run_agent(
        "Soil & Water Management Specialist",
        "Provide short and practical farming tips based on soil, water level and season.",
        data
    )


def final_advisor_agent(selection, profit, tips):
    merged = f"""
    CROP SELECTION DATA:
    {selection}

    PROFIT ANALYSIS:
    {profit}

    FARMING TIPS:
    {tips}
    """

    return run_agent(
        "Senior Farming Advisor",
        "Combine all agent responses into ONE final actionable report for a farmer.",
        merged
    )


# --------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------
st.set_page_config(page_title="Smart Farm Multi-Agent AI", page_icon="🌾")
st.title("🌾 Smart Farm Planning — Multi-Agent AI System")

st.write("This system uses multiple AI agents working together to give the best crop planning advice.")

season = st.selectbox("Season", ["Kharif", "Rabi", "Summer", "Winter"])
climate = st.selectbox("Climate", ["Tropical", "Subtropical", "Temperate"])
soil = st.selectbox("Soil Type", ["Loamy", "Sandy", "Clay"])
water = st.selectbox("Water Availability", ["Low", "Medium", "High"])
area = st.number_input("Farm Area (acres)", 1.0)

if st.button("Run Multi-Agent Analysis"):
    st.info("🤖 Running 4 AI agents...")

    # User data packet
    farm_data = f"""
    Season: {season}
    Climate: {climate}
    Soil: {soil}
    Water: {water}
    Area: {area} acres
    """

    try:
        st.write("🔹 Agent 1: Crop Selection...")
        r1 = crop_selection_agent(farm_data)

        st.write("🔹 Agent 2: Profit Analyst...")
        r2 = profit_agent(farm_data)

        st.write("🔹 Agent 3: Soil & Water Tips...")
        r3 = tips_agent(farm_data)

        st.write("🔹 Agent 4: Final Advisor (Combining All)...")
        final = final_advisor_agent(r1, r2, r3)

        st.success("🌱 FINAL RECOMMENDATION")
        st.write(final)

    except Exception as e:
        st.error("❌ Error: " + str(e))
        st.write("Please try again later.")
