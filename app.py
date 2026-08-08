import os
import json
import tempfile
import streamlit as st
from config import OPENAI_API_KEY, USE_OLLAMA, OLLAMA_MODEL
from src.components.agents import FinancialResearchAgent
from src.components.memory import MemoryManager
from src.components.rag_engine import RAGEngine
from src.utils.pdf_exporter import export_report_to_txt, export_report_to_pdf

# Page Setup & Styling
st.set_page_config(
    page_title="AlphaVest AI Investment Assistant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for ChatGPT-like layout
st.markdown("""
<style>
    .main-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 0.9rem;
        color: #64748B;
        margin-bottom: 10px;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
    .config-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to persist settings into .env
def save_to_env(provider: str, groq_key: str, groq_model: str):
    env_file = ".env"
    env_lines = []
    if os.path.exists(env_file):
        with open(env_file, "r") as f:
            env_lines = f.readlines()
    
    new_lines = []
    p_found = k_found = m_found = False
    for line in env_lines:
        if line.startswith("DEFAULT_PROVIDER="):
            new_lines.append(f"DEFAULT_PROVIDER={provider}\n")
            p_found = True
        elif line.startswith("GROQ_API_KEY="):
            new_lines.append(f"GROQ_API_KEY={groq_key}\n")
            k_found = True
        elif line.startswith("GROQ_MODEL="):
            new_lines.append(f"GROQ_MODEL={groq_model}\n")
            m_found = True
        else:
            new_lines.append(line)
            
    if not p_found:
        new_lines.append(f"DEFAULT_PROVIDER={provider}\n")
    if not k_found:
        new_lines.append(f"GROQ_API_KEY={groq_key}\n")
    if not m_found:
        new_lines.append(f"GROQ_MODEL={groq_model}\n")
        
    with open(env_file, "w") as f:
        f.writelines(new_lines)

    os.environ["DEFAULT_PROVIDER"] = provider
    os.environ["GROQ_API_KEY"] = groq_key
    os.environ["GROQ_MODEL"] = groq_model


# Session State Initializations
if "session_id" not in st.session_state:
    st.session_state.session_id = "session_1"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_output" not in st.session_state:
    st.session_state.latest_output = None
if "generated_report" not in st.session_state:
    st.session_state.generated_report = None

# Model & Provider Session State (Persistent across reloads from .env or st.secrets)
groq_key_default = os.getenv("GROQ_API_KEY", "")
try:
    if not groq_key_default and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
        groq_key_default = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

if "selected_provider" not in st.session_state:
    st.session_state.selected_provider = os.getenv("DEFAULT_PROVIDER", "ollama")
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = groq_key_default
if "groq_model_name" not in st.session_state:
    st.session_state.groq_model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Cached Shared Components
@st.cache_resource
def get_shared_components():
    m_mgr = MemoryManager()
    r_engine = RAGEngine()
    return m_mgr, r_engine

@st.cache_resource
def get_agent_instance(session_id: str, provider: str, api_key: str, model_name: str):
    return FinancialResearchAgent(
        session_id=session_id,
        provider=provider,
        api_key=api_key,
        model_name=model_name
    )

memory_mgr, rag_engine = get_shared_components()

# Resolve active parameters
current_api_key = st.session_state.groq_api_key if st.session_state.selected_provider == "groq" else ""
current_model_name = st.session_state.groq_model_name if st.session_state.selected_provider == "groq" else OLLAMA_MODEL

agent = get_agent_instance(
    session_id=st.session_state.session_id,
    provider=st.session_state.selected_provider,
    api_key=current_api_key,
    model_name=current_model_name
)

# SIDEBAR IMPLEMENTATION
with st.sidebar:
    st.title("📈 AlphaVest Capital")
    st.caption("AI Financial Research Assistant")
    
    # Provider Status Badge
    if st.session_state.selected_provider == "ollama":
        st.success(f"🤖 Active Model: Ollama `{OLLAMA_MODEL}`")
    else:
        st.success(f"⚡ Active Model: Groq `{st.session_state.groq_model_name}`")

    st.divider()

    # Document Uploaders & Knowledge Base Ingestion
    st.subheader("📄 Document Ingestion (RAG)")
    annual_reports = st.file_uploader("Upload Annual Reports (PDF)", type=["pdf"], accept_multiple_files=True)
    quarterly_reports = st.file_uploader("Upload Quarterly Reports / TXT", type=["pdf", "txt"], accept_multiple_files=True)
    
    if st.button("🔨 Build Knowledge Base", use_container_width=True):
        total_chunks = 0
        all_files = (annual_reports or []) + (quarterly_reports or [])
        if all_files:
            with st.spinner("Indexing documents into ChromaDB..."):
                for uploaded_file in all_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    chunks = rag_engine.ingest_file(tmp_path)
                    total_chunks += chunks
                    os.remove(tmp_path)
            st.success(f"Indexed {len(all_files)} documents ({total_chunks} chunks)!")
        else:
            st.info("Please upload PDF or TXT files first.")

    # View Uploaded Reports
    sources = rag_engine.list_indexed_sources()
    if sources:
        with st.expander("📚 Knowledge Base Inventory"):
            for s in sources:
                st.caption(f"• {s}")

    st.divider()

    # Investor Preference Settings
    with st.expander("👤 Investor Profile Settings"):
        client_name = st.text_input("Client Name", value="Valued Client")
        risk_profile = st.selectbox("Risk Tolerance", ["Conservative", "Moderate", "Aggressive"], index=1)
        preferred_sectors = st.multiselect("Preferred Sectors", ["Technology", "Semiconductors", "Healthcare", "Finance", "Energy"], default=["Technology", "Semiconductors"])
        
        if st.button("Save Profile", use_container_width=True):
            memory_mgr.save_investor_profile("default_user", client_name, risk_profile, preferred_sectors, "Capital Growth")
            st.success("Profile Updated!")

    # Session Management
    if st.button("🗑️ Clear Conversation History", use_container_width=True):
        memory_mgr.clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.latest_output = None
        st.session_state.generated_report = None
        st.rerun()

    # WORKFLOW TRACE IN SIDEBAR EXPANDER
    st.divider()
    latest = st.session_state.latest_output or {}
    with st.expander("🔍 Workflow Trace & Execution Details", expanded=False):
        if latest.get("news_data"):
            st.markdown("**Latest Search Trace:**")
            st.caption(latest["news_data"][:400] + "...")
        if latest.get("retrieved_chunks"):
            st.markdown(f"**Retrieved RAG Chunks ({len(latest['retrieved_chunks'])}):**")
            for c in latest["retrieved_chunks"]:
                st.caption(f"• {c['source']} (P.{c['page']})")
        if latest.get("calc_result"):
            st.markdown("**Calculation Result:**")
            st.caption(latest["calc_result"])
        if not latest:
            st.caption("No active execution trace.")

# MAIN SCREEN HEADER, MODEL SELECTION DROPDOWN, MODE SELECTOR & DEDICATED GEAR SETTINGS BUTTON
header_col1, header_col2, header_col3, header_col4 = st.columns([1.7, 1.2, 1.2, 0.3])

with header_col1:
    st.markdown("<div class='main-title'>AI Investment Assistant</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Real-time financial analysis, RAG search & structured reports</div>", unsafe_allow_html=True)

with header_col2:
    groq_label = f"⚡ Groq ({st.session_state.groq_model_name})"
    ollama_label = f"🤖 Local Ollama ({OLLAMA_MODEL})"

    model_options = [ollama_label, groq_label]
    current_index = 0 if st.session_state.selected_provider == "ollama" else 1

    model_choice = st.selectbox(
        "Model Engine",
        model_options,
        index=current_index,
        label_visibility="collapsed"
    )

    if model_choice == ollama_label and st.session_state.selected_provider != "ollama":
        st.session_state.selected_provider = "ollama"
        save_to_env("ollama", st.session_state.groq_api_key, st.session_state.groq_model_name)
        get_agent_instance.clear()
        st.rerun()
    elif model_choice == groq_label and st.session_state.selected_provider != "groq":
        st.session_state.selected_provider = "groq"
        save_to_env("groq", st.session_state.groq_api_key, st.session_state.groq_model_name)
        get_agent_instance.clear()
        st.rerun()

with header_col3:
    app_mode = st.selectbox(
        "Assistant Mode",
        ["💬 Interactive Research Chat", "📊 Structured Report Generator", "🧮 Financial Tools & Analytics"],
        index=0,
        label_visibility="collapsed"
    )

with header_col4:
    # Dedicated Settings Icon Button (Pop-over window with gear icon and no text)
    with st.popover("⚙️", help="API Settings & Model Configuration"):
        st.subheader("⚙️ API Configuration")
        st.caption("Configure Groq API key and model parameters.")
        
        with st.form("settings_popover_form"):
            groq_key_input = st.text_input("Groq Cloud API Key", value=st.session_state.groq_api_key, type="password", help="Get a free Groq API key at https://console.groq.com")
            groq_model_input = st.text_input("Groq Model Name", value=st.session_state.groq_model_name, placeholder="e.g. llama-3.3-70b-versatile, mixtral-8x7b-32768")
            
            save_btn = st.form_submit_button("💾 Save Settings", type="primary", use_container_width=True)
            if save_btn:
                model_name_to_save = groq_model_input or "llama-3.3-70b-versatile"
                st.session_state.groq_api_key = groq_key_input
                st.session_state.groq_model_name = model_name_to_save
                
                save_to_env(st.session_state.selected_provider, groq_key_input, model_name_to_save)
                get_agent_instance.clear()
                st.success("Saved!")
                st.rerun()

# MODE 1: INTERACTIVE RESEARCH CHAT
if app_mode == "💬 Interactive Research Chat":
    chat_container = st.container(height=520, border=True)
    
    with chat_container:
        history = memory_mgr.get_conversation_history(st.session_state.session_id)
        if not history:
            st.info("👋 Welcome to AlphaVest Capital! Ask any stock query (e.g., 'Research NVIDIA stock', 'Compare Microsoft and Google', 'Calculate CAGR').")
        
        for msg in history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    if user_prompt := st.chat_input("Ask a financial question..."):
        with chat_container:
            with st.chat_message("user"):
                st.write(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing market data & running agents..."):
                    try:
                        output = agent.process_user_query(user_prompt)
                        st.session_state.latest_output = output
                        st.write(output["response"])
                    except Exception as err:
                        st.error(f"Execution error: {str(err)}. If using Groq API, check API key in ⚙️ Settings.")
        st.rerun()

# MODE 2: STRUCTURED REPORT GENERATOR
elif app_mode == "📊 Structured Report Generator":
    st.subheader("Generate Pydantic-Validated Investment Report")
    comp_input = st.text_input("Enter Company / Asset Name", value="NVIDIA Corporation")
    
    if st.button("🚀 Generate Structured Investment Report", type="primary"):
        with st.spinner(f"Generating full investment research report for {comp_input}..."):
            try:
                report = agent.generate_structured_report(comp_input)
                st.session_state.generated_report = report
                st.success("Report Generated Successfully!")
            except Exception as err:
                st.error(f"Error generating report: {str(err)}. Check API keys in Settings.")

    if st.session_state.generated_report:
        report = st.session_state.generated_report
        st.divider()
        st.header(f"📈 Investment Report: {report.get('company_name', 'N/A')}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Overview & Business Model")
            st.write(f"**Overview:** {report.get('company_overview')}")
            st.write(f"**Business Model:** {report.get('business_model')}")
        with col2:
            st.subheader("Industry Analysis")
            st.write(report.get('industry_analysis'))

        st.subheader("Investment Thesis & Final Recommendation")
        st.info(report.get('investment_summary_and_recommendation'))

        # Download Options (TXT & PDF)
        st.divider()
        st.subheader("📥 Export & Download Report")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp_txt:
            export_report_to_txt(report, tmp_txt.name)
            tmp_txt_path = tmp_txt.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
            export_report_to_pdf(report, tmp_pdf.name)
            tmp_pdf_path = tmp_pdf.name

        target_email = st.text_input("Recipient Email Address (Module 11)", value="manager@alphavestcapital.com")

        if "export_status" not in st.session_state:
            st.session_state.export_status = None

        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            with open(tmp_txt_path, "rb") as f:
                st.download_button("Download TXT", f, file_name=f"{comp_input}_Report.txt", mime="text/plain", use_container_width=True)
        with col_d2:
            with open(tmp_pdf_path, "rb") as f:
                st.download_button("Download PDF", f, file_name=f"{comp_input}_Report.pdf", mime="application/pdf", use_container_width=True)
        with col_d3:
            if st.button("📧 Send via Gmail (Module 11)", use_container_width=True):
                from src.components.tools import send_email_report
                from src.utils.pdf_exporter import format_report_for_email
                formatted_email_body = format_report_for_email(report)
                res = send_email_report.invoke({
                    "recipient_email": target_email,
                    "subject": f"Investment Research Report: {comp_input}",
                    "report_body": formatted_email_body
                })
                st.session_state.export_status = res

        if st.session_state.export_status:
            st.markdown("---")
            st.success(st.session_state.export_status)

# MODE 3: FINANCIAL TOOLS & ANALYTICS
elif app_mode == "🧮 Financial Tools & Analytics":
    st.subheader("🧮 Interactive Financial Calculations")
    col_c1, col_c2, col_c3 = st.columns(3)
    
    with col_c1:
        st.markdown("##### Calculate CAGR")
        s_val = st.number_input("Start Value ($)", value=100.0)
        e_val = st.number_input("End Value ($)", value=250.0)
        yrs = st.number_input("Years", value=5, min_value=1)
        if st.button("Calculate CAGR"):
            from src.components.tools import calculate_cagr
            st.success(calculate_cagr.invoke({"start_value": s_val, "end_value": e_val, "num_years": yrs}))

    with col_c2:
        st.markdown("##### Calculate YoY Growth")
        curr = st.number_input("Current Period ($)", value=150000.0)
        prior = st.number_input("Prior Period ($)", value=120000.0)
        if st.button("Calculate Growth"):
            from src.components.tools import calculate_annual_growth
            st.success(calculate_annual_growth.invoke({"current_period": curr, "prior_period": prior}))

    with col_c3:
        st.markdown("##### Calculate ROI")
        inv = st.number_input("Initial Investment ($)", value=10000.0)
        fin = st.number_input("Final Value ($)", value=18500.0)
        if st.button("Calculate ROI"):
            from src.components.tools import calculate_roi
            st.success(calculate_roi.invoke({"initial_investment": inv, "final_value": fin}))
