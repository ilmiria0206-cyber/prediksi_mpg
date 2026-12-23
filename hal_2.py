from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model_mpg.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.sidebar.markdown("#### Halaman Prediksi 💡")
st.title("Prediksi Efisiensi BBM di Jalan Tol")
st.write("Masukkan spesifikasi mobil untuk memperoleh estimasi hwy.")

c1, c2, c3 = st.columns(3)
displ = c1.number_input("Kapasitas mesin (liter)", 1.6, 7.0, 2.4, 0.1)
cyl = c2.selectbox("Jumlah silinder", [4, 5, 6, 8])
cty = c3.number_input("Efisiensi dalam kota (mpg)", 9, 35, 18, 1)

if st.button("Prediksi hwy", type="primary"):
    data_baru = pd.DataFrame([{"displ": displ, "cyl": cyl, "cty": cty}])
    hasil = float(model.predict(data_baru)[0])
    st.metric("Estimasi hwy", f"{hasil:.2f} mpg")
    st.success(f"Setara sekitar {hasil * 0.425144:.1f} km per liter.")
    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption("Hasil merupakan estimasi model berdasarkan data latih, bukan jaminan.")
