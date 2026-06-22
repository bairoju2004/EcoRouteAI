"""
dashboard.py
------------
Step 7 of EcoRoute AI pipeline.

Purpose:
    Streamlit app that:
    - Takes origin/destination input from the user
    - Calls optimizer.py to get baseline route + EcoRoute AI optimized route
    - Renders both on a Folium map (different colors)
    - Shows side-by-side comparison: predicted emissions, distance, time

Run:
    streamlit run src/dashboard.py
"""

import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="EcoRoute AI", layout="wide")

st.title("EcoRoute AI - Carbon-Aware Route Recommendation")
st.caption("Extension of: Somantri et al., 'Carbon Footprint Management Architecture "
           "in Urban Mobility Systems', IEEE Access 2025")

col1, col2 = st.columns(2)
with col1:
    origin = st.text_input("Origin address / coordinates", "")
with col2:
    destination = st.text_input("Destination address / coordinates", "")

if st.button("Find Routes"):
    if not origin or not destination:
        st.warning("Please enter both origin and destination.")
    else:
        # TODO: wire this up to optimizer.py once Steps 4-6 are complete
        st.info("Optimizer not yet connected. Implement Steps 4-6 first, then call "
                "get_baseline_route() and get_optimized_route() here.")

        # Placeholder map centered at a default location - replace with geocoded origin
        m = folium.Map(location=[20.5937, 78.9629], zoom_start=5)
        st_folium(m, width=900, height=500)

# Placeholder results comparison table
st.subheader("Route Comparison (placeholder - populate once optimizer is connected)")
st.table({
    "Metric": ["Distance (km)", "Predicted Emission (kg CO2)", "Estimated Time (min)"],
    "Baseline Route": ["-", "-", "-"],
    "EcoRoute AI Route": ["-", "-", "-"],
})
