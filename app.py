import re
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from graph import ClaimState, build_graph, DRAFT_START, DRAFT_END
from pdf_export import draft_to_pdf_bytes

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    st.error("חסר מפתח API של OpenAI. אנא ודא שקובץ ה-.env מוגדר כראוי.")
    st.stop()

st.set_page_config(
    page_title="סוכן תביעות קטנות",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Build and cache the LangGraph app so it's constructed only once per session
@st.cache_resource
def get_app():
    return build_graph()

app = get_app()

# Convert draft markdown to PDF bytes, cached by the draft's text content
@st.cache_data(show_spinner=False)
def get_draft_pdf_bytes(draft_text: str) -> bytes:
    return draft_to_pdf_bytes(draft_text)

css_path = Path(__file__).parent / "style.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Top header
st.markdown("""
<div class="top-header">
    <div class="logo-section">
        <div class="logo-icon">⚖️</div>
        <div class="logo-text">
            <div class="logo-title">סוכן AI לתביעות קטנות</div>
            <div class="logo-subtitle">ניסוח מקצועי של כתבי תביעה - אינו מהווה ייעוץ משפטי</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

INITIAL_GREETING = (
    "שלום! כדי שנוכל להתחיל, תאר/י לי בקצרה על מה התביעה "
    "(למשל: קניתי מוצר פגום, נותן שירות שלא הגיע וכו')."
)

# Return a brand-new ClaimState with the initial greeting message
def fresh_state() -> ClaimState:
    return {
        "messages": [AIMessage(content=INITIAL_GREETING)],
        "phase": "collecting",
    }

if "graph_state" not in st.session_state:
    st.session_state.graph_state = fresh_state()

# New case button
col1, col2, col3 = st.columns([1, 5, 1])
with col1:
    if st.button("+ תיק חדש", key="new_case_btn"):
        st.session_state.graph_state = fresh_state()
        st.rerun()

# Strip the DRAFT_START/DRAFT_END wrapped block from a message for chat display
def strip_draft_markers(text: str) -> str:
    return re.sub(
        rf"{re.escape(DRAFT_START)}.*?{re.escape(DRAFT_END)}", "", text,
        flags=re.DOTALL,
    ).strip()

# Chat messages
for msg in st.session_state.graph_state["messages"]:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        display_text = strip_draft_markers(msg.content)
        st.write(display_text or msg.content)

user_input = st.chat_input("הקלד/י את תשובתך כאן...")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    st.session_state.graph_state["messages"].append(HumanMessage(content=user_input))

    try:
        typing_placeholder = st.empty()
        typing_placeholder.markdown("""
        <div class="typing-indicator">
            <div class="typing-dots">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
            <div class="typing-avatar">⚖️</div>
        </div>
        """, unsafe_allow_html=True)

        new_state = app.invoke(st.session_state.graph_state)
        st.session_state.graph_state = new_state
        typing_placeholder.empty()
        latest_msg = new_state["messages"][-1].content
        display_text = strip_draft_markers(latest_msg)
        with st.chat_message("assistant"):
            st.write(display_text or latest_msg)
    except Exception as e:
        st.error(f"אירעה שגיאה בעיבוד הבקשה. נסה/י שוב בעוד רגע. ({e})")

if st.session_state.graph_state.get("draft"):
    st.markdown("<br>", unsafe_allow_html=True)
    st.success("✅ טיוטת כתב התביעה מוכנה - אפשר לבקש כל תיקון בה בהמשך השיחה.")

    with st.expander("📄 צפייה בטיוטה הנוכחית", expanded=True):
        st.markdown(
            f'<div class="draft-preview">{st.session_state.graph_state["draft"]}</div>',
            unsafe_allow_html=True
        )
    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        st.download_button(
            label="💾 הורדה כ-Markdown",
            data=st.session_state.graph_state["draft"],
            file_name="כתב_תביעה.md",
            mime="text/markdown",
            use_container_width=True
        )

    with dl_col2:
        try:
            pdf_bytes = get_draft_pdf_bytes(st.session_state.graph_state["draft"])
            st.download_button(
                label="📄 הורדה כ-PDF",
                data=pdf_bytes,
                file_name="כתב_תביעה.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"לא ניתן היה להפיק PDF כרגע. אפשר להוריד את הטיוטה כ-Markdown בינתיים. ({e})")