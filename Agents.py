from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from tavily import TavilyClient
from langchain.tools import tool

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"
SYSTEM_PROMPT = """You are a helpful city assistant.
- Answer general questions about cities.
- Use the weather tool for current weather and the news tool for latest news.
- Never invent current weather or news information.
- Explain tool results clearly and mention when a tool was not approved."""


def create_city_agent(
    groq_api_key: str,
    openweather_api_key: str,
    tavily_api_key: str,
):
    """Create an agent with only the tools whose API keys are configured."""
    tools = []

    if openweather_api_key:

        @tool
        def get_weather(city: str) -> str:
            """Get the current weather for a city in India."""
            try:
                response = requests.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={
                        "q": f"{city},IN",
                        "appid": openweather_api_key,
                        "units": "metric",
                    },
                    timeout=10,
                )
                response.raise_for_status()
            except requests.HTTPError:
                return "The weather service rejected the request. Check your API key and city."
            except requests.RequestException:
                return "Weather request failed. Check your connection and API key."

            try:
                data = response.json()
                temperature = data["main"]["temp"]
                description = data["weather"][0]["description"]
                humidity = data["main"]["humidity"]
            except (KeyError, IndexError, TypeError, ValueError):
                return "The weather service returned an unexpected response."

            return (
                f"Weather in {city}: {description}, {temperature}°C "
                f"(humidity: {humidity}%)."
            )

        tools.append(get_weather)

    if tavily_api_key:

        @tool
        def get_news(city: str) -> str:
            """Get the latest news about a city."""
            response = TavilyClient(api_key=tavily_api_key).search(
                query=f"latest news in {city}",
                search_depth="basic",
                max_results=3,
            )
            results = response.get("results", [])
            if not results:
                return f"No recent news found for {city}."

            return "\n\n".join(
                f"**{item.get('title', 'Untitled')}**\n"
                f"{item.get('content', '')[:300]}\n"
                f"{item.get('url', '')}"
                for item in results
            )

        tools.append(get_news)

    model = ChatGroq(
        model=MODEL_NAME,
        temperature=0.4,
        api_key=groq_api_key,
    )
    middleware = (
        [
            HumanInTheLoopMiddleware(
                interrupt_on={
                    item.name: {
                        "allowed_decisions": ["approve", "reject"],
                    }
                    for item in tools
                }
            )
        ]
        if tools
        else []
    )

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block["text"])
            for block in content
            if isinstance(block, dict) and "text" in block
        )
    return str(content)


def _handle_agent_result(result: dict) -> None:
    interrupts = result.get("__interrupt__", ())
    if interrupts:
        st.session_state.pending_approval = interrupts[0].value
        return

    messages = result.get("messages", [])
    if messages:
        st.session_state.chat_history.append(
            {"role": "assistant", "content": _message_text(messages[-1].content)}
        )
    st.session_state.pending_approval = None


def _resume_agent(approved: bool) -> None:
    pending = st.session_state.pending_approval
    if not pending:
        return

    action_requests = pending.get("action_requests", [])
    decisions = [
        {"type": "approve"} if approved else {"type": "reject"}
        for _ in action_requests
    ]
    try:
        with st.spinner("The assistant is working..."):
            result = st.session_state.agent.invoke(
                Command(resume={"decisions": decisions}),
                st.session_state.agent_config,
            )
        _handle_agent_result(result)
    except Exception as error:
        st.session_state.pending_approval = None
        st.session_state.ui_error = (
            f"Could not continue the conversation ({type(error).__name__}). "
            "Check your API configuration and connection."
        )


def main() -> None:
    st.set_page_config(
        page_title="City Assistant",
        page_icon="🌆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1050px; padding-top: 2rem; }
        [data-testid="stChatMessage"] { border-radius: 14px; }
        .hero { padding: 1.4rem 1.6rem; border-radius: 18px;
                background: linear-gradient(120deg, #123b55, #286a71);
                color: white; margin-bottom: 1.2rem; }
        .hero h1 { margin: 0; color: white; }
        .hero p { margin: .4rem 0 0; opacity: .88; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.title("🌆 City Assistant")
    st.sidebar.caption("Ask about a city, its weather, or the latest news.")
    st.sidebar.subheader("Service connections")
    st.sidebar.caption("Configure keys in your .env file, then restart the app.")
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    weather_api_key = os.getenv("OPENWEATHER_API_KEY", "")
    news_api_key = os.getenv("TAVILY_API_KEY", "")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Available tools**")
    st.sidebar.write(f"{'🟢' if weather_api_key else '⚪'} Current weather")
    st.sidebar.write(f"{'🟢' if news_api_key else '⚪'} Latest city news")
    st.sidebar.caption("Tool calls pause here for your approval before running.")

    credentials = (groq_api_key, weather_api_key, news_api_key)
    signature = hashlib.sha256("\0".join(credentials).encode()).hexdigest()
    previous_signature = st.session_state.get("credential_signature")
    if signature != previous_signature:
        st.session_state.credential_signature = signature
        st.session_state.agent = (
            create_city_agent(*credentials) if groq_api_key else None
        )
        st.session_state.thread_id = str(uuid4())
        st.session_state.agent_config = {
            "configurable": {"thread_id": st.session_state.thread_id}
        }
        st.session_state.chat_history = []
        st.session_state.pending_approval = None
        if previous_signature is not None:
            st.session_state.configuration_notice = (
                "Service settings changed; the conversation has been restarted."
            )

    if st.sidebar.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid4())
        st.session_state.agent_config = {
            "configurable": {"thread_id": st.session_state.thread_id}
        }
        st.session_state.chat_history = []
        st.session_state.pending_approval = None
        st.rerun()

    st.markdown(
        """
        <div class="hero">
          <h1>City Assistant</h1>
          <p>Helpful answers about places, powered by live weather and news tools.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if notice := st.session_state.pop("configuration_notice", None):
        st.info(notice)
    if error := st.session_state.pop("ui_error", None):
        st.error(error)

    if not groq_api_key:
        st.warning("Add your Groq API key in the sidebar to start a conversation.")
    elif not weather_api_key and not news_api_key:
        st.info("Chat is ready. Add an OpenWeather or Tavily key to enable live tools.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    pending = st.session_state.pending_approval
    if pending:
        st.warning("The assistant wants to use a tool. Review the request:")
        for request in pending.get("action_requests", []):
            with st.expander(f"🔎 {request.get('name', 'Tool call')}", expanded=True):
                st.json(request.get("args", {}))
                if request.get("description"):
                    st.caption(request["description"])
        approve_col, reject_col, _ = st.columns([1, 1, 4])
        if approve_col.button("Approve tool call(s)", type="primary"):
            _resume_agent(approved=True)
            st.rerun()
        if reject_col.button("Reject", use_container_width=True):
            _resume_agent(approved=False)
            st.rerun()
    elif groq_api_key:
        if prompt := st.chat_input("Ask about a city..."):
            prompt = prompt.strip()
            if prompt:
                st.session_state.chat_history.append(
                    {"role": "user", "content": prompt}
                )
                try:
                    with st.spinner("Thinking..."):
                        result = st.session_state.agent.invoke(
                            {"messages": [{"role": "user", "content": prompt}]},
                            st.session_state.agent_config,
                        )
                    _handle_agent_result(result)
                except Exception as error:
                    st.session_state.ui_error = (
                        f"Could not get a response ({type(error).__name__}). "
                        "Check your API configuration and connection."
                    )
                st.rerun()


if __name__ == "__main__":
    main()
