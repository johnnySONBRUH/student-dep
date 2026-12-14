import streamlit as st

st.set_page_config(page_title="CareCompass", layout="wide")

pg = st.navigation(
    [
        st.Page("pages/home.py", title="Home"),
        st.Page("pages/classifier.py", title="Classifier"),
    ]
)

pg.run()
