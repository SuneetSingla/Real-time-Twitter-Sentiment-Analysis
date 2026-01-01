import streamlit as st
from model_utils import predict_sentiment

st.set_page_config(page_title="Real-Time Twitter Sentiment Analysis")

st.title("Real-Time Twitter Sentiment Analyzer")
st.write("Enter a tweet or text below to analyze sentiment in real time.")

user_input = st.text_area("Enter text")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        prediction = predict_sentiment(user_input)
        st.success(f"Predicted Sentiment: **{prediction}**")
    else:
        st.warning("Please enter some text.")
