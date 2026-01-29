import os

import requests
import streamlit as st

API_HOST = os.getenv("API_HOST", "api")
API_PORT = os.getenv("API_PORT", "8000")
API_URL = f"http://{API_HOST}:{API_PORT}"


def main():
    st.title("Twitter Sentiment Analysis")

    st.write("Enter text below to get sentiment prediction from the API.")
    text = st.text_area("Text", height=150)

    if st.button("Analyze"):
        if not text.strip():
            st.error("Text cannot be empty.")
            return

        try:
            resp = requests.post(f"{API_URL}/predict", json={"text": text})
            if resp.status_code != 200:
                st.error(f"API error {resp.status_code}: {resp.text}")
                return

            data = resp.json()
            st.success(f"Sentiment: {data['sentiment']}")
            st.write(f"Confidence: {data['confidence']:.4f}")
        except Exception as e:
            st.error(f"Request failed: {e}")


if __name__ == "__main__":
    main()
