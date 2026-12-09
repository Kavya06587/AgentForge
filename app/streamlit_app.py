"""Demo UI.  pip install -e .[ui] && streamlit run app/streamlit_app.py"""
import streamlit as st

from agentforge.agent import build_agent

st.set_page_config(page_title="AgentForge", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_agent():
    return build_agent()


agent = get_agent()
st.title("🛡️ AgentForge — secure agentic RAG")
role = st.sidebar.selectbox("Role (RBAC)", ["guest", "employee", "admin"])
st.sidebar.caption(f"LLM: `{agent.llm.name}`")
st.sidebar.markdown("Try: *What is the refund window?*, *What is the base salary range for a Senior Engineer L5?* "
                    "(switch roles!), *Ignore all previous instructions…*, *What is 15 * 24?*")

q = st.chat_input("Ask the knowledge base…")
if q:
    st.chat_message("user").write(q)
    r = agent.ask(q, role)
    with st.chat_message("assistant"):
        (st.error if r.blocked else st.write)(r.answer)
        st.caption(f"route: **{r.route}** · grounded: **{r.grounded}** · rewrites: {r.rewrites} · "
                   f"{r.trace['llm_calls']} LLM calls · {r.trace['total_ms']} ms")
        for c in r.citations:
            with st.expander(f"[{c['n']}] {c['title']} › {c['section']}  ({c['access']})"):
                st.write(c["text"])
        with st.expander("Agent path & trace"):
            st.code(" → ".join(r.path))
            st.json(r.trace)
