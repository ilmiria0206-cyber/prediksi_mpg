from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

DATA_PATH = Path(__file__).parent / "dataset/mpg.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()
angka = ["displ", "cyl", "cty", "hwy"]

st.sidebar.markdown("#### Halaman EDA 🔍")
st.title("Exploratory Data Analysis")
st.write("Eksplorasi dataset mpg: spesifikasi mobil dan efisiensi BBM.")

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Data", len(df))
c2.metric("Jumlah Atribut", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))

st.subheader("Sampel Data")
st.dataframe(df.head())
st.subheader("Statistik Deskriptif")
st.dataframe(df[angka].describe().T)

st.subheader("1. Distribusi hwy")
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df, x="hwy", kde=True, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("2. Hubungan Kapasitas Mesin dengan hwy")
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(data=df, x="displ", y="hwy", hue="drv", ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("3. Korelasi Antarvariabel")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(df[angka].corr(), annot=True, cmap="Blues", vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)
plt.close(fig)
st.info("Catatan: korelasi tidak menunjukkan hubungan sebab akibat.")
