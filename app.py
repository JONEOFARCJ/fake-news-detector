import streamlit as st
from model import predict_news

st.title("📰 Fake News Detector")

user_input = st.text_area("Enter News Text:")

if st.button("Check"):
    if user_input:
        result = predict_news(user_input)

        if result == "FAKE":
            st.error("❌ This news is FAKE")
        else:
            st.success("✅ This news is REAL")
    else:
        st.warning("Please enter some text")