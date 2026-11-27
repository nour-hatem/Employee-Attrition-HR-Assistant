"""Optional Streamlit UI entry point."""
import streamlit as st

st.set_page_config(page_title="Employee Attrition HR Assistant", page_icon="◌")
st.title("Employee Attrition HR Assistant")
st.caption("Human-centered decision support — not an employment decision.")
st.info("Connect the configured LangGraph workflow here. Show sources, uncertainty, correction, and human-review options.")
