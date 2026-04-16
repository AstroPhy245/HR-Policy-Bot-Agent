"""
capstone_streamlit.py — HR Policy Bot
Run: streamlit run capstone_streamlit.py
"""
import streamlit as st
import uuid
import os
import datetime
import chromadb
from dotenv import load_dotenv
from typing import TypedDict, List
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Policy Bot",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS — full dark theme ──────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── DARK MAIN BACKGROUND ── */
    .stApp {
        background: #0d1117 !important;
    }

    /* All text in main area */
    .stApp, .stApp p, .stApp div, .stApp span, .stApp label,
    .stApp h1, .stApp h2, .stApp h3, .stApp li, .stApp strong {
        color: #e6edf3 !important;
    }

    /* Main block container */
    .main .block-container {
        max-width: 860px;
        padding-top: 1rem;
        padding-bottom: 2rem;
        background: #0d1117 !important;
    }

    /* ── SIDEBAR ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%) !important;
        border-right: 1px solid #30363d !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e6edf3 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255,255,255,0.08) !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        width: 100%;
        font-weight: 500;
        transition: all 0.2s;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,0.15) !important;
        border-color: #58a6ff !important;
    }
    hr {
        border-color: #30363d !important;
    }

    /* ── HEADER CARD ── */
    .header-card {
        background: linear-gradient(135deg, #1c2d3e 0%, #1a3a5c 100%);
        border: 1px solid #30363d;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        color: #e6edf3 !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .header-card h1 {
        margin: 0;
        font-size: 26px;
        font-weight: 700;
        color: #e6edf3 !important;
    }
    .header-card p {
        margin: 6px 0 0 0;
        font-size: 14px;
        color: #8b949e !important;
    }

    /* ── CHAT MESSAGES ── */
    .stChatMessage {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 12px !important;
        margin-bottom: 8px !important;
    }
    /* User message slightly different */
    .stChatMessage[data-testid="chat-message-user"] {
        background: #1c2d3e !important;
    }
    /* All text inside chat bubbles */
    .stChatMessage p,
    .stChatMessage div,
    .stChatMessage span,
    .stChatMessage li,
    .stChatMessage strong {
        color: #e6edf3 !important;
    }

    /* ── CHAT INPUT ── */
    .stChatInputContainer,
    [data-testid="stChatInput"] {
        background: #161b22 !important;
        border: 2px solid #30363d !important;
        border-radius: 12px !important;
    }
    .stChatInputContainer:focus-within {
        border-color: #58a6ff !important;
        box-shadow: 0 0 0 3px rgba(88,166,255,0.15) !important;
    }
    .stChatInputContainer textarea,
    [data-testid="stChatInput"] textarea {
        background: #161b22 !important;
        color: #e6edf3 !important;
    }
    .stChatInputContainer textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #6e7681 !important;
    }

    /* ── SPINNER ── */
    .stSpinner > div {
        border-top-color: #58a6ff !important;
    }

    /* ── STATUS BADGE ── */
    .status-badge {
        display: inline-block;
        background: rgba(56,139,253,0.15);
        color: #58a6ff !important;
        border: 1px solid rgba(56,139,253,0.4);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 500;
        margin-top: 8px;
    }

    /* ── TOPIC PILLS ── */
    .topic-pill {
        background: rgba(255,255,255,0.05);
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 4px 10px;
        margin: 3px 0;
        font-size: 12px;
        color: #c9d1d9 !important;
        display: block;
    }

    /* ── FAITHFULNESS BAR ── */
    .faith-bar {
        font-size: 11px;
        color: #6e7681 !important;
        margin-top: 6px;
        padding-top: 4px;
        border-top: 1px solid #21262d;
    }

    /* ── SCROLLBAR ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0d1117; }
    ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #58a6ff; }
</style>
""", unsafe_allow_html=True)

# ── Documents ─────────────────────────────────────────────────
DOCUMENTS = [
    {"id": "doc_001", "topic": "Annual Leave Policy", "text": "All full-time employees are entitled to 18 days of paid annual leave per calendar year. Part-time employees receive leave on a pro-rata basis proportional to their contracted hours. Annual leave accrues at a rate of 1.5 days per month from the date of joining. Employees must apply for annual leave at least 5 working days in advance using the HR portal. Leave cannot be taken in the probation period (first 3 months) except in exceptional circumstances approved by the department head. Unused leave can be carried forward to the next year up to a maximum of 9 days; any excess lapses on December 31st. Employees may encash up to 5 days of unused leave per year, subject to manager and HR approval. The encashment rate is calculated based on the employee's current basic salary divided by 30, multiplied by the number of days encashed. In cases of resignation or termination, accrued and unused leave will be settled in the final settlement. Leave during notice periods requires explicit approval from the reporting manager and HR."},
    {"id": "doc_002", "topic": "Sick Leave Policy", "text": "Employees are entitled to 12 days of paid sick leave per calendar year. Sick leave does not carry forward to the next year and cannot be encashed. For sick leave of 1 to 2 consecutive days, employees must notify their reporting manager via email or phone before 10:00 AM on the first day of absence. For sick leave of 3 or more consecutive days, a medical certificate from a registered medical practitioner must be submitted to HR within 2 working days of returning to work. Sick leave taken without proper notification or documentation may be treated as loss of pay (LOP) at the discretion of HR. Employees on a medical leave of more than 10 consecutive days must submit a fitness certificate before resuming duties. Sick leave cannot be applied on the day before or after a public holiday without a medical certificate. Repeated patterns of sick leave on Mondays, Fridays, or adjacent to holidays will be reviewed by HR."},
    {"id": "doc_003", "topic": "Payroll and Salary Structure", "text": "Salaries are processed on the 28th of every month. If the 28th falls on a weekend or public holiday, salaries are credited on the last working day before that date. The salary structure consists of: Basic Salary (40% of CTC), House Rent Allowance or HRA (20% of Basic), Special Allowance (variable), Provident Fund or PF contribution (12% of Basic deducted from employee, matched by employer), Professional Tax (as applicable by state), and TDS (Tax Deducted at Source based on declared investments). Employees must submit their investment declarations by April 15th of each financial year to avoid excess TDS deduction. Revised investment proofs must be submitted by February 28th. Salary slips are available on the employee self-service portal by the 1st of the following month."},
    {"id": "doc_004", "topic": "Work From Home Policy", "text": "The company offers a hybrid work model. Employees are required to be present in the office a minimum of 3 days per week (Tuesday, Wednesday, and Thursday are mandatory office days). Monday and Friday may be work-from-home days subject to manager approval. Employees must apply for WFH through the HR portal at least one working day in advance. Ad-hoc WFH requests on the same day require approval from the reporting manager via email, copied to HR. Employees working from home are expected to be available on all official communication channels during standard working hours of 9:30 AM to 6:30 PM. WFH is not permitted during the first 6 months for new joiners."},
    {"id": "doc_005", "topic": "Onboarding Process", "text": "New employees must complete the onboarding process within the first 30 days of joining. The onboarding checklist includes: (1) Submission of all required documents — educational certificates, previous employment relieving letter, identity proof, address proof, PAN card, and bank account details — within the first 3 working days. (2) Completion of the mandatory HR induction session held every Monday at 10:00 AM. (3) IT setup: laptop, email ID, and system access will be provisioned by the IT team within 24 hours of joining. (4) Completion of the online compliance training modules (POSH, Data Security, Code of Conduct) on the LMS portal within 15 days. (5) Buddy assignment: each new joiner is assigned an onboarding buddy from their team for the first 30 days."},
    {"id": "doc_006", "topic": "Code of Conduct", "text": "All employees are expected to maintain the highest standards of professional conduct at all times. Key principles include: Integrity — employees must be honest in all business dealings. Respect — all employees must treat colleagues, clients, and vendors with respect regardless of their position, gender, religion, caste, or nationality. Confidentiality — employees must not share company data or client information with external parties without explicit authorization. Conflict of Interest — employees must disclose any personal or financial interest that may conflict with the company's interests. Social Media — employees must not post negative remarks about the company, clients, or colleagues. Violation of the code of conduct may result in disciplinary action ranging from a written warning to termination."},
    {"id": "doc_007", "topic": "Performance Appraisal Process", "text": "The company follows an annual performance appraisal cycle running from April 1st to March 31st. The process has four stages: (1) Self-Assessment by employees (April 1-10). (2) Manager Review (April 11-25). (3) Calibration by department heads (April 26 to May 5). (4) Communication of final ratings by May 15th. Performance is rated on a 5-point scale: Outstanding (5), Exceeds Expectations (4), Meets Expectations (3), Needs Improvement (2), Unsatisfactory (1). Salary increments are effective from April 1st and are linked to the performance rating. Employees who join after October 1st are not eligible for increment in the immediate appraisal cycle."},
    {"id": "doc_008", "topic": "Health Insurance and Benefits", "text": "The company provides a Group Health Insurance policy for all permanent employees from the date of joining. Employee coverage is Rs. 5 lakhs per annum. Employees may enroll their spouse, up to 2 dependent children (under 25 years), and parents by paying an additional premium. Parental coverage is Rs. 8,000 per annum per parent. The insurance covers hospitalization, daycare procedures, pre and post hospitalization (30 and 60 days respectively), and maternity up to Rs. 50,000. Pre-existing conditions are covered after a 12-month waiting period. Cashless hospitalization is available at network hospitals. Employees receive a wellness allowance of Rs. 5,000 per year for gym memberships or wellness apps."},
    {"id": "doc_009", "topic": "Resignation and Exit Process", "text": "Employees who wish to resign must submit a formal resignation letter to their reporting manager and copy HR at hr@company.com. The notice period is 60 days for all employees except those in probation who have a 30-day notice period. Notice period begins from the date the resignation is formally accepted in the HR portal. Notice period buyout is available at one month's gross salary per month of notice period bought out. The full and final settlement is processed within 45 working days of the last working day and includes unpaid salary, leave encashment, reimbursement claims, and deduction of outstanding advances. Experience letters and relieving letters are issued after the full and final settlement is completed."},
    {"id": "doc_010", "topic": "Anti-Harassment and POSH Policy", "text": "The company is committed to providing a safe and respectful work environment free from sexual harassment, in accordance with the POSH Act 2013. Sexual harassment includes unwelcome physical contact, requests for sexual favors, sexually colored remarks, and any other unwelcome verbal or non-verbal conduct of a sexual nature. Complaints must be filed with the Internal Complaints Committee (ICC) within 3 months of the incident. The ICC will investigate within 90 days. The identity of the complainant is kept confidential. Retaliation against a complainant is strictly prohibited. All employees must complete the mandatory POSH training on the LMS portal during onboarding and annually thereafter."},
    {"id": "doc_011", "topic": "Travel and Expense Reimbursement", "text": "Employees traveling for official purposes are eligible for reimbursements per the travel policy. Domestic air travel is permitted for distances above 500 km and must be booked through the company's approved travel portal at least 5 days in advance. Economy class only. Road travel is reimbursed at Rs. 12 per kilometer for personal vehicles. Hotel accommodation is reimbursed up to Rs. 3,500 per night for Tier 1 cities and Rs. 2,500 for Tier 2/3 cities. Daily meal allowance is Rs. 800 per day. All claims must be submitted within 15 days of returning from travel with original bills. Claims after 30 days will not be reimbursed. Mobile and internet expense reimbursement is up to Rs. 1,500 per month for eligible employees."},
    {"id": "doc_012", "topic": "Maternity and Paternity Leave", "text": "Maternity Leave: Female employees are entitled to 26 weeks (182 days) of paid maternity leave for the first two live births, as per the Maternity Benefit (Amendment) Act 2017. For the third birth onwards, maternity leave is 12 weeks. The employee must have worked for at least 80 days in the 12 months preceding the expected delivery date. Paternity Leave: Male employees are entitled to 10 days of paid paternity leave, to be taken within 30 days of the child's birth. Adoption Leave: Employees adopting a child under 3 months of age are entitled to 12 weeks of paid adoption leave. All maternity, paternity, and adoption leaves are fully paid and do not affect annual leave entitlement."},
]

KB_TOPICS = [d["topic"] for d in DOCUMENTS]

# ── Load agent (cached) ────────────────────────────────────────
@st.cache_resource
def load_agent():
    llm      = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.Client()
    try:
        client.delete_collection("capstone_kb")
    except:
        pass
    collection = client.create_collection("capstone_kb")

    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS]
    )

    class CapstoneState(TypedDict):
        question:      str
        messages:      List[dict]
        route:         str
        retrieved:     str
        sources:       List[str]
        tool_result:   str
        answer:        str
        faithfulness:  float
        eval_retries:  int
        employee_name: str

    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES = 2

    def memory_node(state):
        msgs = state.get("messages", []) + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6: msgs = msgs[-6:]
        name = state.get("employee_name", "")
        q = state["question"].lower()
        if "my name is" in q:
            try: name = state["question"].split("my name is")[-1].strip().split()[0].capitalize()
            except: pass
        return {"messages": msgs, "employee_name": name}

    def router_node(state):
        q      = state["question"]
        msgs   = state.get("messages", [])
        recent = "; ".join(f"{m['role']}: {m['content'][:60]}" for m in msgs[-3:-1]) or "none"
        prompt = f"""Route for a company HR Policy Bot.
options: retrieve (HR KB for policies), memory_only (repeat/recall), tool (today's date or deadline calculation).
recent: {recent}
question: {q}
Reply ONE word only: retrieve / memory_only / tool"""
        d = llm.invoke(prompt).content.strip().lower()
        if "memory" in d:   d = "memory_only"
        elif "tool" in d:   d = "tool"
        else:               d = "retrieve"
        return {"route": d}

    def retrieval_node(state):
        q_emb  = embedder.encode([state["question"]]).tolist()
        res    = collection.query(query_embeddings=q_emb, n_results=3)
        chunks = res["documents"][0]
        topics = [m["topic"] for m in res["metadatas"][0]]
        ctx    = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
        return {"retrieved": ctx, "sources": topics}

    def skip_retrieval_node(state):
        return {"retrieved": "", "sources": []}

    def tool_node(state):
        try:
            today   = datetime.date.today()
            weekday = today.strftime("%A")
            month_end = (datetime.date(today.year, today.month + 1, 1) - datetime.timedelta(days=1)
                         if today.month < 12 else datetime.date(today.year, 12, 31))
            days_left = (month_end - today).days
            return {"tool_result": (
                f"Today's date is {today.strftime('%B %d, %Y')} ({weekday}). "
                f"There are {days_left} days remaining in {today.strftime('%B %Y')}. "
                f"Current year: {today.year}."
            )}
        except:
            return {"tool_result": f"Today's date is {datetime.date.today().isoformat()}."}

    def answer_node(state):
        ctx_parts = []
        if state.get("retrieved"):   ctx_parts.append(f"HR POLICY KNOWLEDGE BASE:\n{state['retrieved']}")
        if state.get("tool_result"): ctx_parts.append(f"DATE/TIME INFORMATION:\n{state['tool_result']}")
        ctx      = "\n\n".join(ctx_parts)
        name     = state.get("employee_name", "")
        name_note = f" You are speaking with {name}." if name else ""
        sys_content = (
            f"You are a professional HR Policy Assistant for company employees.{name_note}\n"
            "Answer using ONLY the information provided in the context below.\n"
            "Do not invent policies, numbers, or rules not in the context.\n"
            "If the answer is not in context, say: \"I don't have that specific policy detail. Please contact HR at hr@company.com or ext. 1001.\"\n"
            "Be professional, empathetic, and concise. Use bullet points for multi-part answers.\n\n" + ctx
        ) if ctx else f"You are a professional HR Policy Assistant.{name_note} Answer from conversation history only."
        if state.get("eval_retries", 0) > 0:
            sys_content += "\nIMPORTANT: Use ONLY context above."
        lc_msgs = [SystemMessage(content=sys_content)]
        for m in state.get("messages", [])[:-1]:
            lc_msgs.append(HumanMessage(content=m["content"]) if m["role"] == "user"
                           else AIMessage(content=m["content"]))
        lc_msgs.append(HumanMessage(content=state["question"]))
        return {"answer": llm.invoke(lc_msgs).content}

    def eval_node(state):
        ctx     = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)
        if not ctx: return {"faithfulness": 1.0, "eval_retries": retries + 1}
        try:
            s = float(llm.invoke(
                f"Rate faithfulness 0.0-1.0, reply with number only.\nContext:{ctx}\nAnswer:{state.get('answer','')[:300]}"
            ).content.strip().split()[0])
            s = max(0.0, min(1.0, s))
        except: s = 0.5
        return {"faithfulness": s, "eval_retries": retries + 1}

    def save_node(state):
        return {"messages": state.get("messages", []) + [{"role": "assistant", "content": state["answer"]}]}

    def route_decision(state):
        r = state.get("route", "retrieve")
        return "tool" if r == "tool" else "skip" if r == "memory_only" else "retrieve"

    def eval_decision(state):
        return ("save"
                if state.get("faithfulness", 1.0) >= FAITHFULNESS_THRESHOLD
                or state.get("eval_retries", 0) >= MAX_EVAL_RETRIES
                else "answer")

    g = StateGraph(CapstoneState)
    for name, fn in [
        ("memory",   memory_node),    ("router",  router_node),
        ("retrieve", retrieval_node), ("skip",    skip_retrieval_node),
        ("tool",     tool_node),      ("answer",  answer_node),
        ("eval",     eval_node),      ("save",    save_node),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges("router", route_decision,
                            {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    for n in ["retrieve", "skip", "tool"]:
        g.add_edge(n, "answer")
    g.add_edge("answer", "eval")
    g.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
    g.add_edge("save", END)

    return g.compile(checkpointer=MemorySaver()), embedder, collection


# ── Load ──────────────────────────────────────────────────────
try:
    agent_app, embedder, collection = load_agent()
    agent_ready = True
except Exception as e:
    agent_ready = False
    st.error(f"❌ Failed to load agent: {e}")
    st.stop()

# ── Session state ─────────────────────────────────────────────
if "messages"  not in st.session_state: st.session_state.messages  = []
if "thread_id" not in st.session_state: st.session_state.thread_id = str(uuid.uuid4())[:8]
if "emp_name"  not in st.session_state: st.session_state.emp_name  = ""

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏢 HR Policy Bot")
    st.markdown("*Powered by LangGraph + ChromaDB*")
    st.markdown("---")

    if st.session_state.emp_name:
        st.markdown(f"👤 **{st.session_state.emp_name}**")
    st.markdown(f"🔗 Session: `{st.session_state.thread_id}`")
    st.markdown(f"📚 **{collection.count()} policy documents loaded**")

    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages  = []
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.emp_name  = ""
        st.rerun()

    st.markdown("---")
    st.markdown("**📋 Topics Covered**")
    for t in KB_TOPICS:
        st.markdown(f"<span class='topic-pill'>• {t}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**💡 Try asking:**")
    st.markdown("- *How many annual leaves do I get?*")
    st.markdown("- *What is the notice period?*")
    st.markdown("- *When is salary credited?*")
    st.markdown("- *What is today's date?*")

    st.markdown("---")
    st.markdown("<p style='font-size:11px;opacity:0.6;'>📧 hr@company.com | ☎ Ext. 1001</p>",
                unsafe_allow_html=True)

# ── Main header ───────────────────────────────────────────────
st.markdown("""
<div class="header-card">
    <h1>🏢 HR Policy Bot</h1>
    <p>Your 24/7 HR assistant — instant answers on leave, payroll, benefits, onboarding & company policies.</p>
    <span class="status-badge">✅ Ready — 12 policy documents loaded</span>
</div>
""", unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("""👋 Hello! I'm your HR Policy Assistant.

I can help you with:
- 📅 **Leave policies** — annual leave, sick leave, maternity/paternity
- 💰 **Payroll** — salary dates, components, tax declarations
- 🏠 **Work from home** — hybrid policy, WFH eligibility
- 🩺 **Benefits** — health insurance, wellness allowance
- 📝 **Onboarding** — documents needed, process steps
- 🚪 **Exit process** — notice periods, full & final settlement

What would you like to know? You can also tell me your name for a personalized experience!""")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("faith", 0) > 0:
            faith = msg["faith"]
            bar   = "🟢" if faith >= 0.8 else "🟡" if faith >= 0.6 else "🔴"
            sources = msg.get("sources", [])
            src_txt = f" | 📂 {', '.join(sources[:2])}" if sources else ""
            st.markdown(
                f"<div class='faith-bar'>{bar} Faithfulness: {faith:.2f}{src_txt}</div>",
                unsafe_allow_html=True
            )

# ── Chat input ────────────────────────────────────────────────
if prompt := st.chat_input("Ask an HR policy question..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Looking up the policy..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent_app.invoke({"question": prompt}, config=config)
            answer  = result.get("answer", "Sorry, I could not generate an answer.")
            faith   = result.get("faithfulness", 0.0)
            sources = result.get("sources", [])
            emp     = result.get("employee_name", "")
            if emp: st.session_state.emp_name = emp

        st.markdown(answer)
        if faith > 0:
            bar     = "🟢" if faith >= 0.8 else "🟡" if faith >= 0.6 else "🔴"
            src_txt = f" | 📂 {', '.join(sources[:2])}" if sources else ""
            st.markdown(
                f"<div class='faith-bar'>{bar} Faithfulness: {faith:.2f}{src_txt}</div>",
                unsafe_allow_html=True
            )

    st.session_state.messages.append({
        "role": "assistant", "content": answer,
        "faith": faith, "sources": sources
    })