import streamlit as st
import os
import re
import math
from dotenv import load_dotenv
from utils import extract_text_from_pdf, extract_text_from_txt, clean_text
from models import summarize_text, extract_clauses
from rag_engine import initialize_rag, query_rag

# Load environment variables (e.g., MISTRAL_API_KEY from .env)
load_dotenv()

# Basic App Config
st.set_page_config(page_title="ClearPolicy", page_icon="📄", layout="wide")


def normalize_markdown_output(content):
    """Normalize LLM output so markdown renders as rich text instead of code blocks."""
    if not content:
        return ""

    text = content.strip()

    # If the model wrapped the entire answer in a markdown code fence, unwrap it.
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*\n?(.*?)\n?```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    # Sometimes models escape newlines literally; convert when needed.
    if "\\n" in text and "\n" not in text:
        text = text.replace("\\n", "\n")

    return text


def inject_custom_css(theme_mode="Light"):
    is_dark = str(theme_mode).lower() == "dark"
    palette = {
        "bg": "#0f172a" if is_dark else "#f7f9fc",
        "surface": "#111827" if is_dark else "#ffffff",
        "text": "#e5e7eb" if is_dark else "#172033",
        "muted": "#93a4bf" if is_dark else "#5f6d85",
        "accent": "#14b8a6" if is_dark else "#0f766e",
        "accent_soft": "#113737" if is_dark else "#dff3ef",
        "border": "#243247" if is_dark else "#e6ebf4",
        "app_bg": "radial-gradient(circle at 5% 0%, #111d34 0%, #0f172a 35%, #0f172a 100%)" if is_dark else "radial-gradient(circle at 5% 0%, #edf5ff 0%, #f7f9fc 35%, #f7f9fc 100%)",
        "hero_bg": "linear-gradient(135deg, #121f36 0%, #0f2a3f 100%)" if is_dark else "linear-gradient(135deg, #ffffff 0%, #f2f9ff 100%)",
        "sidebar_bg": "linear-gradient(180deg, #0f172a 0%, #111827 100%)" if is_dark else "linear-gradient(180deg, #fbfdff 0%, #f6f8fc 100%)",
        "badge_text": "#9deee3" if is_dark else "#0a4f49",
        "badge_border": "#2a6661" if is_dark else "#b5e4db",
        "shadow": "0 10px 30px rgba(2, 6, 23, 0.35)" if is_dark else "0 10px 30px rgba(15, 23, 42, 0.06)",
    }

    css_template = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --cp-bg: __BG__;
        --cp-surface: __SURFACE__;
        --cp-text: __TEXT__;
        --cp-muted: __MUTED__;
        --cp-accent: __ACCENT__;
        --cp-accent-soft: __ACCENT_SOFT__;
        --cp-border: __BORDER__;
        --cp-shadow: __SHADOW__;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }

    .stApp {
        background: __APP_BG__;
        color: var(--cp-text);
    }

    .cp-hero {
        background: __HERO_BG__;
        border: 1px solid var(--cp-border);
        border-radius: 20px;
        padding: 1.2rem 1.4rem;
        box-shadow: var(--cp-shadow);
        margin-bottom: 1rem;
        animation: cp-slide-up 420ms ease-out both;
    }

    .cp-hero h1 {
        font-size: 2.15rem;
        line-height: 1.1;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.03em;
    }

    .cp-hero p {
        margin: 0;
        color: var(--cp-muted);
        font-size: 1.02rem;
    }

    .cp-badge {
        display: inline-block;
        margin-bottom: 0.55rem;
        padding: 0.25rem 0.62rem;
        border-radius: 999px;
        background: var(--cp-accent-soft);
        color: __BADGE_TEXT__;
        border: 1px solid __BADGE_BORDER__;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.02em;
    }

    .cp-kpi {
        background: var(--cp-surface);
        border: 1px solid var(--cp-border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        box-shadow: var(--cp-shadow);
        transition: transform 180ms ease, box-shadow 180ms ease;
        animation: cp-fade-in 360ms ease-out both;
    }

    .cp-kpi:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 26px rgba(15, 23, 42, 0.16);
    }

    .cp-kpi-label {
        color: var(--cp-muted);
        font-size: 0.82rem;
        margin-bottom: 0.2rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    .cp-kpi-value {
        color: var(--cp-text);
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.015em;
        word-break: break-word;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid var(--cp-border);
        background: __SIDEBAR_BG__;
    }

    button[kind="primary"] {
        border-radius: 10px;
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 9px 9px 0 0;
        padding: 0.6rem 0.95rem;
        font-weight: 700;
    }

    .cp-topbar {
        background: var(--cp-surface);
        border: 1px solid var(--cp-border);
        border-radius: 14px;
        padding: 0.7rem 0.9rem;
        box-shadow: var(--cp-shadow);
        margin-bottom: 0.7rem;
        animation: cp-fade-in 420ms ease-out both;
    }

    .cp-topbar-title {
        font-weight: 800;
        letter-spacing: -0.01em;
        color: var(--cp-text);
        margin-bottom: 0.1rem;
    }

    .cp-topbar-sub {
        color: var(--cp-muted);
        font-size: 0.9rem;
        margin: 0;
    }

    @keyframes cp-fade-in {
        from { opacity: 0; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes cp-slide-up {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (prefers-reduced-motion: reduce) {
        .cp-hero, .cp-kpi, .cp-topbar {
            animation: none !important;
            transition: none !important;
        }
    }

    @media (max-width: 768px) {
        .cp-hero h1 {
            font-size: 1.55rem;
        }
        .cp-hero {
            padding: 1rem;
        }
    }
    </style>
    """

    for key, value in palette.items():
        css_template = css_template.replace(f"__{key.upper()}__", value)

    st.markdown(css_template, unsafe_allow_html=True)


def render_hero():
    st.markdown(
        """
        <section class="cp-hero">
          <span class="cp-badge">AI POLICY ANALYSIS</span>
          <h1>ClearPolicy: Policy-to-Plain-English Translator</h1>
          <p>Upload any policy document to get a readable summary, critical clauses, and grounded Q&A in one workflow.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _format_kpi_card(label, value):
    return (
        f"<div class='cp-kpi'><div class='cp-kpi-label'>{label}</div>"
        f"<div class='cp-kpi-value'>{value}</div></div>"
    )


def render_document_insights(text, uploaded_file):
    if not text:
        return

    word_count = len(text.split())
    char_count = len(text)
    read_minutes = max(1, math.ceil(word_count / 220))
    file_label = uploaded_file.name if uploaded_file is not None else "Document"

    st.markdown("### Document Insights")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_format_kpi_card("File", file_label), unsafe_allow_html=True)
    with c2:
        st.markdown(_format_kpi_card("Words", f"{word_count:,}"), unsafe_allow_html=True)
    with c3:
        st.markdown(_format_kpi_card("Characters", f"{char_count:,}"), unsafe_allow_html=True)
    with c4:
        st.markdown(_format_kpi_card("Reading Time", f"~{read_minutes} min"), unsafe_allow_html=True)


def render_empty_state():
    with st.container(border=True):
        st.markdown("### Ready When You Are")
        st.markdown("Upload a policy document from the sidebar and click **Process Document**.")
        st.caption("Tip: text-based PDFs generally produce the cleanest summaries.")


def render_summary_actions(summary_text):
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Summary (.md)",
            data=summary_text or "",
            file_name="clearpolicy_summary.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Summary (.txt)",
            data=summary_text or "",
            file_name="clearpolicy_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )


def build_combined_report(summary_text, clauses_text, source_name="Document"):
    return (
        "# ClearPolicy Analysis Report\n\n"
        f"- Source: {source_name}\n\n"
        "## Executive Summary\n\n"
        f"{normalize_markdown_output(summary_text)}\n\n"
        "---\n\n"
        "## Critical Clauses And Obligations\n\n"
        f"{normalize_markdown_output(clauses_text)}\n"
    )


def render_top_action_bar(report_md):
    st.markdown(
        """
        <div class='cp-topbar'>
            <div class='cp-topbar-title'>Analysis Completed</div>
            <p class='cp-topbar-sub'>Export the complete report or continue exploring the tabs below.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button(
            "Download Full Report (.md)",
            data=report_md,
            file_name="clearpolicy_full_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Full Report (.txt)",
            data=report_md,
            file_name="clearpolicy_full_report.txt",
            mime="text/plain",
            use_container_width=True,
        )


def _normalize_heading_text(heading):
    return re.sub(r"[^a-z0-9 ]", "", heading.lower()).strip()


def _map_heading_to_section(heading):
    normalized = _normalize_heading_text(heading)
    if any(k in normalized for k in ["cover", "included", "benefit"]):
        return "What This Policy Covers"
    if any(k in normalized for k in ["not covered", "exclusion", "excluded"]):
        return "What Is Not Covered"
    if any(k in normalized for k in ["waiting", "condition", "eligibility", "period"]):
        return "Waiting Periods And Conditions"
    if any(k in normalized for k in ["cost", "copay", "co pay", "deductible", "pay"]):
        return "Costs You May Need To Pay"
    if any(k in normalized for k in ["renewal", "cancel", "termination"]):
        return "Renewal And Cancellation"
    if any(k in normalized for k in ["checklist", "action", "next step"]):
        return "Quick Action Checklist"
    return None


def extract_summary_sections(summary_markdown):
    sections = {
        "What This Policy Covers": [],
        "What Is Not Covered": [],
        "Waiting Periods And Conditions": [],
        "Costs You May Need To Pay": [],
        "Renewal And Cancellation": [],
        "Quick Action Checklist": [],
    }

    if not summary_markdown:
        return sections

    current_section = None
    lines = normalize_markdown_output(summary_markdown).splitlines()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        heading_match = re.match(r"^#{1,6}\s+(.+)$", line)
        if heading_match:
            mapped = _map_heading_to_section(heading_match.group(1))
            if mapped:
                current_section = mapped
            continue

        if current_section is None:
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", line)
        numbered_match = re.match(r"^\d+[.)]\s+(.+)$", line)

        if bullet_match:
            item = bullet_match.group(1).strip()
        elif numbered_match:
            item = numbered_match.group(1).strip()
        else:
            item = line

        if item and item.lower() != "not specified":
            sections[current_section].append(item)

    return sections


def render_summary_cards(summary_markdown):
    sections = extract_summary_sections(summary_markdown)
    st.markdown("### Quick Read")

    card_order = [
        ("What This Policy Covers", "✅"),
        ("What Is Not Covered", "⛔"),
        ("Waiting Periods And Conditions", "⏳"),
        ("Costs You May Need To Pay", "💰"),
        ("Renewal And Cancellation", "🔁"),
        ("Quick Action Checklist", "🧭"),
    ]

    col1, col2 = st.columns(2)
    for idx, (title, icon) in enumerate(card_order):
        col = col1 if idx % 2 == 0 else col2
        with col:
            with st.container(border=True):
                st.markdown(f"**{icon} {title}**")
                items = sections.get(title, [])
                if items:
                    for item in items[:5]:
                        st.markdown(f"- {item}")
                else:
                    st.caption("Not clearly specified in summary output.")


if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Light"

inject_custom_css(st.session_state.ui_theme)
render_hero()

# --- SIDEBAR & SETUP ---
with st.sidebar:
    st.header("Workspace")
    st.caption("Configure your key, upload a policy, and run analysis.")

    st.selectbox("Theme", ["Light", "Dark"], key="ui_theme")
    
    # API Key Handling
    env_api_key = os.getenv("MISTRAL_API_KEY", "")
    api_key_input = st.text_input("Mistral AI API Key", type="password", value=env_api_key, 
                                  help="Provide your API key or set MISTRAL_API_KEY in your .env file")
    
    api_key = api_key_input if api_key_input else env_api_key
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload Policy Document", type=["pdf", "txt"])

    if uploaded_file is not None:
        st.caption(f"Selected: {uploaded_file.name}")

    process_button = st.button(
        "Process Document",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )

    st.markdown("---")
    st.caption("For best results, process one document at a time.")

# --- SESSION STATE ---
if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "clauses" not in st.session_state:
    st.session_state.clauses = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_processed" not in st.session_state:
    st.session_state.doc_processed = False

# --- LOGIC TRIGGER ---
if process_button and uploaded_file is not None:
    with st.spinner("Extracting text..."):
        if uploaded_file.name.endswith(".pdf"):
            text = extract_text_from_pdf(uploaded_file)
        else:
            text = extract_text_from_txt(uploaded_file)
            
        cleaned_text = clean_text(text)
        
        if not cleaned_text:
            st.error("Could not extract any text. Document might be empty or scanned.")
        else:
            st.session_state.extracted_text = cleaned_text
            
            with st.spinner("Generating Summary..."):
                st.session_state.summary = normalize_markdown_output(summarize_text(cleaned_text, api_key))
            
            with st.spinner("Extracting Key Clauses..."):
                st.session_state.clauses = normalize_markdown_output(extract_clauses(cleaned_text, api_key))
            
            with st.spinner("Initializing Chatbot Memory..."):
                success = initialize_rag(cleaned_text)
                if success:
                    st.session_state.doc_processed = True
                    # Clear past chat history for new doc
                    st.session_state.chat_history = [] 
                else:
                    st.error("Failed to initialize conversational memory.")
                    
            st.success("Document processed successfully!")

# --- MAIN UI TABS ---
if st.session_state.doc_processed:
    summary_text = normalize_markdown_output(st.session_state.summary)
    clauses_text = normalize_markdown_output(st.session_state.clauses)
    source_name = uploaded_file.name if uploaded_file is not None else "Document"
    full_report_md = build_combined_report(summary_text, clauses_text, source_name)

    render_top_action_bar(full_report_md)
    render_document_insights(st.session_state.extracted_text, uploaded_file)
    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📝 Plain English Summary", "⚖️ Key Clauses", "💬 Policy Chat"])
    
    # 1. Summary Tab
    with tab1:
        st.subheader("Executive Summary")
        render_summary_actions(summary_text)
        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        render_summary_cards(summary_text)

        with st.expander("View Full Summary", expanded=True):
            st.markdown(summary_text)
        
        with st.expander("View Original Extracted Text"):
            # Limit display size to avoid UI freeze
            st.text(st.session_state.extracted_text[:5000] + "\n\n... (truncated for display)")
            
    # 2. Key Clauses Tab
    with tab2:
        st.subheader("Critical Clauses & Obligations")
        # Mistral returns markdown
        with st.container(border=True):
            st.markdown(clauses_text)
        
    # 3. Policy Chat (RAG) Tab
    with tab3:
        st.subheader("Ask Questions About Your Policy")
        st.caption("Answers are generated based ONLY on the uploaded document context.")

        quick_prompts = [
            "What are the top exclusions in this policy?",
            "What costs do I have to pay from my pocket?",
            "When can this policy be cancelled or not renewed?",
        ]
        q1, q2, q3 = st.columns(3)
        selected_query = None
        with q1:
            if st.button("Top Exclusions", use_container_width=True):
                selected_query = quick_prompts[0]
        with q2:
            if st.button("Out-of-Pocket Costs", use_container_width=True):
                selected_query = quick_prompts[1]
        with q3:
            if st.button("Renewal/Cancellation", use_container_width=True):
                selected_query = quick_prompts[2]
        
        # Display chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.chat_message("user").write(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(normalize_markdown_output(msg["content"]))
                
        # Chat input element
        user_query = st.chat_input("E.g., What is my deductible? Can I cancel anytime?")
        active_query = user_query or selected_query
        
        if active_query:
            # Show user message
            st.chat_message("user").write(active_query)
            # Add to history
            st.session_state.chat_history.append({"role": "user", "content": active_query})
            
            # Predict and show assistant message
            with st.spinner("Thinking..."):
                response = query_rag(active_query, api_key)
                response = normalize_markdown_output(response)
                with st.chat_message("assistant"):
                    st.markdown(response if response else "")
                # Add to history
                st.session_state.chat_history.append({"role": "assistant", "content": response})

else:
    render_empty_state()
