
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Movie Recommendation Dashboard", layout="wide")

@st.cache_data
def load():
    return pd.read_csv("mymoviedb(1).csv")

df = load()

st.title("🎬 Advanced MovieDB Streamlit Dashboard")

st.sidebar.header("Filters")

cols = df.columns.tolist()

title_col = next((c for c in cols if "title" in c.lower()), cols[0])

query = st.sidebar.text_input("Search movie")

if query:
    filtered = df[df[title_col].astype(str).str.contains(query, case=False, na=False)]
else:
    filtered = df.copy()

st.metric("Total Movies", len(filtered))
st.dataframe(filtered, use_container_width=True)

st.subheader("Dataset Overview")
st.write(filtered.describe(include="all"))

st.subheader("Quick Recommendation")
if len(filtered):
    st.success(f"Try: {filtered.iloc[0][title_col]}")
