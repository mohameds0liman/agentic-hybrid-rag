import streamlit as st

from src.graph.graph_app import ChatGraphApp
#streamlit run user_app.py --server.port 8502

st.set_page_config(page_title="SSA")
st.title("SSA Chat Bot")

if "messages" not in st.session_state:
    st.session_state.messages=[]
if "graph_app" not in st.session_state:
    st.session_state.graph_app=ChatGraphApp()
if "graph_messages" not in st.session_state:
    st.session_state.graph_messages=[]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input=st.chat_input("Type your message")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    result=st.session_state.graph_app.invoke({"question": user_input, "messages": st.session_state.graph_messages})
    answer=str(result["answer"])
    st.session_state.graph_messages=list(result["messages"])

    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})