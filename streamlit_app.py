import streamlit as st

st.set_page_config(layout="wide")

pg = st.navigation([
    st.Page("halaman_utama.py", title="Halaman Utama", icon="🏠"),
    st.Page("hal_1.py", title="EDA", icon="🔍"),
    st.Page("hal_2.py", title="Prediksi MPG", icon="💡"),
])
pg.run()
