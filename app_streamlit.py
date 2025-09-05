# app_streamlit.py
import streamlit as st
from chatbot import ChatBot

st.set_page_config(page_title="Conversational AI Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Conversational AI Chatbot")
st.markdown("Built with **Transformers** and **Streamlit** for ML placement projects.")

# Initialize chatbot
@st.cache_resource
def load_bot():
    return ChatBot()

bot = load_bot()

# Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.text_input("You:", key="input")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = bot.get_response(user_input)
    st.session_state.messages.append({"role": "bot", "content": response})

# Display conversation
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**🤖 Bot:** {msg['content']}")
