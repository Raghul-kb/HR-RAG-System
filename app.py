"""
AI-Powered HR & Employee Assistant
Tech: Streamlit + Groq API + ChromaDB + RAG
"""

import os
import json
import uuid
import datetime
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from pypdf import PdfReader
import docx

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="AI HR Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "documents")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
USERS_FILE = os.path.join(BASE_DIR, "users.json")
LOGS_FILE = os.path.join(BASE_DIR, "chat_logs.json")

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

GROQ_MODEL = "llama-3.3-70b-versatile"

# Paste your Groq API key here (get one free at https://console.groq.com)
GROQ_API_KEY = ""

# ----------------------------------------------------------------------
# DEFAULT USERS (first run setup)
# ----------------------------------------------------------------------
DEFAULT_USERS = {
    "hr1": {"password": "hr123", "role": "hr", "name": "HR Admin"},
    "emp1": {"password": "emp123", "role": "employee", "name": "John Doe"},
    "emp2": {"password": "emp123", "role": "employee", "name": "Jane Smith"},
}


def load_users():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w") as f:
            json.dump(DEFAULT_USERS, f, indent=2)
    with open(USERS_FILE, "r") as f:
        return json.load(f)


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def load_logs():
    if not os.path.exists(LOGS_FILE):
        with open(LOGS_FILE, "w") as f:
            json.dump([], f)
    with open(LOGS_FILE, "r") as f:
        return json.load(f)


def save_log(entry):
    logs = load_logs()
    logs.append(entry)
    with open(LOGS_FILE, "w") as f:
        json.dump(logs, f, indent=2)


# ----------------------------------------------------------------------
# CHROMA DB SETUP
# ----------------------------------------------------------------------
@st.cache_resource
def get_chroma_collection():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name="hr_documents",
        embedding_function=embed_fn,
    )
    return collection


# ----------------------------------------------------------------------
# GROQ CLIENT
# ----------------------------------------------------------------------
def get_groq_client():
    api_key = (
        os.environ.get("GROQ_API_KEY")
        or st.session_state.get("groq_api_key", "")
        or GROQ_API_KEY
    )
    if not api_key or api_key == "PASTE_YOUR_GROQ_API_KEY_HERE":
        return None
    return Groq(api_key=api_key)


# ----------------------------------------------------------------------
# DOCUMENT PROCESSING
# ----------------------------------------------------------------------
def extract_text(file_path, file_name):
    ext = file_name.lower().split(".")[-1]
    text = ""
    if ext == "pdf":
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text() or ""
    elif ext == "docx":
        d = docx.Document(file_path)
        text = "\n".join([p.text for p in d.paragraphs])
    elif ext in ("txt", "md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text


def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def add_document_to_chroma(file_path, file_name, category):
    collection = get_chroma_collection()
    text = extract_text(file_path, file_name)
    if not text.strip():
        return 0
    chunks = chunk_text(text)
    ids = [f"{file_name}_{i}_{uuid.uuid4().hex[:6]}" for i in range(len(chunks))]
    metadatas = [
        {"source": file_name, "category": category, "chunk": i}
        for i in range(len(chunks))
    ]
    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return len(chunks)


def remove_document_from_chroma(file_name):
    collection = get_chroma_collection()
    try:
        all_data = collection.get()
        ids_to_delete = [
            id_ for id_, meta in zip(all_data["ids"], all_data["metadatas"])
            if meta.get("source") == file_name
        ]
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)
    except Exception:
        return 0


def list_uploaded_docs():
    collection = get_chroma_collection()
    try:
        all_data = collection.get()
        sources = {}
        for meta in all_data["metadatas"]:
            src = meta.get("source", "unknown")
            cat = meta.get("category", "general")
            sources[src] = cat
        return sources
    except Exception:
        return {}


def auto_index_default_documents():
    """On first run, automatically index any documents already in DOCS_DIR
    (e.g. the bundled sample policy file) so employees can ask questions
    without HR needing to upload anything manually."""
    collection = get_chroma_collection()
    if collection.count() > 0:
        return
    for fname in os.listdir(DOCS_DIR):
        if fname.lower().split(".")[-1] in ("pdf", "docx", "txt", "md"):
            fpath = os.path.join(DOCS_DIR, fname)
            add_document_to_chroma(fpath, fname, "General Policy")


# ----------------------------------------------------------------------
# RAG QUERY
# ----------------------------------------------------------------------
def rag_query(question, top_k=4):
    collection = get_chroma_collection()
    count = collection.count()
    if count == 0:
        context = ""
        sources = []
    else:
        results = collection.query(query_texts=[question], n_results=min(top_k, count))
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        context = "\n\n---\n\n".join(docs)
        sources = list(set(m.get("source", "unknown") for m in metas))

    client = get_groq_client()
    if client is None:
        return (
            "⚠️ Groq API key not configured. Please set the GROQ_API_KEY "
            "environment variable or enter it in the sidebar.",
            sources,
        )

    system_prompt = (
        "You are a professional and friendly AI HR Assistant for a company. "
        "Answer employee questions clearly and concisely based ONLY on the "
        "provided company document context below. "
        "If the context does not contain the answer, politely say that the "
        "information is not available in the company policy documents and "
        "suggest the employee contact the HR department directly. "
        "Do not make up policies. Be warm, supportive, and professional.\n\n"
        f"COMPANY DOCUMENT CONTEXT:\n{context if context else 'No documents available yet.'}"
    )

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0.3,
            max_tokens=800,
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"⚠️ Error calling Groq API: {e}"

    return answer, sources


# ----------------------------------------------------------------------
# AUTH
# ----------------------------------------------------------------------
def login_screen():
    st.markdown(
        """
        <div style="text-align:center; padding: 20px 0;">
            <h1 style="color:#2C3E50;">🏢 AI HR & Employee Assistant</h1>
            <p style="color:#7f8c8d; font-size:18px;">
                Smart, RAG-powered HR support — available 24/7
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        with st.container(border=True):
            st.subheader("🔐 Login")
            role_choice = st.radio(
                "Login as", ["Employee", "HR"], horizontal=True
            )
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            login_btn = st.button("Login", use_container_width=True, type="primary")

            if login_btn:
                users = load_users()
                user = users.get(username)
                expected_role = "employee" if role_choice == "Employee" else "hr"
                if user and user["password"] == password and user["role"] == expected_role:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.session_state.role = user["role"]
                    st.session_state.name = user["name"]
                    st.rerun()
                else:
                    st.error("Invalid credentials or role mismatch.")

            st.divider()
            with st.expander("ℹ️ Demo credentials"):
                st.markdown(
                    """
                    **HR Login**
                    - Username: `hr1`  |  Password: `hr123`

                    **Employee Login**
                    - Username: `emp1`  |  Password: `emp123`
                    - Username: `emp2`  |  Password: `emp123`
                    """
                )

    with st.sidebar:
        st.subheader("⚙️ AI HR Assistant")
        st.caption("")


def logout():
    for key in ["logged_in", "username", "role", "name"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()


# ----------------------------------------------------------------------
# EMPLOYEE DASHBOARD
# ----------------------------------------------------------------------
def employee_dashboard():
    with st.sidebar:
        st.markdown(f"### 👋 Welcome, {st.session_state.name}")
        st.caption(f"Role: Employee  |  Username: {st.session_state.username}")
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            logout()

    st.title("💬 AI HR Assistant — Employee Chat")
    st.caption(
        "Ask me anything about company policies, leave rules, holidays, "
        "salary process, onboarding, work-from-home policy, and more."
    )

    docs = list_uploaded_docs()
    if not docs:
        st.warning(
            "⚠️ No company documents have been uploaded yet. "
            "Please contact HR, or answers may be limited."
        )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption(f"📄 Sources: {', '.join(msg['sources'])}")

    # Quick suggestion buttons
    st.markdown("##### 💡 Quick Questions")
    cols = st.columns(4)
    quick_qs = [
        "What is the leave policy?",
        "What is the work-from-home policy?",
        "How does the salary process work?",
        "What are the company holidays?",
    ]
    clicked_q = None
    for i, q in enumerate(quick_qs):
        if cols[i].button(q, use_container_width=True):
            clicked_q = q

    user_input = st.chat_input("Type your question here...")
    question = user_input or clicked_q

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = rag_query(question)
            st.markdown(answer)
            if sources:
                st.caption(f"📄 Sources: {', '.join(sources)}")

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

        # Log interaction for HR monitoring
        save_log({
            "timestamp": datetime.datetime.now().isoformat(),
            "user": st.session_state.username,
            "name": st.session_state.name,
            "question": question,
            "answer": answer,
            "sources": sources,
        })

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# ----------------------------------------------------------------------
# HR DASHBOARD
# ----------------------------------------------------------------------
def hr_dashboard():
    with st.sidebar:
        st.markdown(f"### 👋 Welcome, {st.session_state.name}")
        st.caption(f"Role: HR Admin  |  Username: {st.session_state.username}")
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            logout()

    st.title("🛠️ HR Admin Dashboard")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📁 Manage Documents", "💬 Ask Assistant", "📊 Employee Interactions", "👥 Manage Users"]
    )

    # ---------------- Tab 1: Manage Documents ----------------
    with tab1:
        st.subheader("Upload Company Documents")
        st.caption(
            "Upload policies (PDF, DOCX, TXT, MD). These will be chunked, "
            "embedded, and stored in ChromaDB for the RAG system."
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            uploaded_files = st.file_uploader(
                "Choose files",
                type=["pdf", "docx", "txt", "md"],
                accept_multiple_files=True,
            )
        with col2:
            category = st.selectbox(
                "Category",
                ["General Policy", "Leave Policy", "Holidays", "Salary Process",
                 "Onboarding", "Work From Home", "Other"],
            )

        if uploaded_files and st.button("📤 Upload & Index Documents", type="primary"):
            for uf in uploaded_files:
                file_path = os.path.join(DOCS_DIR, uf.name)
                with open(file_path, "wb") as f:
                    f.write(uf.getbuffer())
                n_chunks = add_document_to_chroma(file_path, uf.name, category)
                st.success(f"✅ '{uf.name}' indexed into {n_chunks} chunks (Category: {category})")

        st.divider()
        st.subheader("📚 Indexed Documents")
        docs = list_uploaded_docs()
        if not docs:
            st.info("No documents uploaded yet.")
        else:
            for src, cat in docs.items():
                c1, c2, c3 = st.columns([3, 2, 1])
                c1.write(f"📄 **{src}**")
                c2.write(f"`{cat}`")
                if c3.button("🗑️ Remove", key=f"del_{src}"):
                    n = remove_document_from_chroma(src)
                    fpath = os.path.join(DOCS_DIR, src)
                    if os.path.exists(fpath):
                        os.remove(fpath)
                    st.success(f"Removed {n} chunks for '{src}'.")
                    st.rerun()

    # ---------------- Tab 2: Ask Assistant ----------------
    with tab2:
        st.subheader("Test the AI Assistant")
        st.caption("Ask questions the same way employees would, to verify document responses.")

        if "hr_chat_history" not in st.session_state:
            st.session_state.hr_chat_history = []

        for msg in st.session_state.hr_chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    st.caption(f"📄 Sources: {', '.join(msg['sources'])}")

        hr_question = st.chat_input("Ask a test question...", key="hr_chat_input")
        if hr_question:
            st.session_state.hr_chat_history.append({"role": "user", "content": hr_question})
            with st.chat_message("user"):
                st.markdown(hr_question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, sources = rag_query(hr_question)
                st.markdown(answer)
                if sources:
                    st.caption(f"📄 Sources: {', '.join(sources)}")
            st.session_state.hr_chat_history.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

    # ---------------- Tab 3: Employee Interactions ----------------
    with tab3:
        st.subheader("Employee Interaction Logs")
        logs = load_logs()
        if not logs:
            st.info("No employee interactions logged yet.")
        else:
            st.metric("Total Queries", len(logs))
            for log in reversed(logs[-50:]):
                with st.container(border=True):
                    st.markdown(
                        f"**{log['name']}** (`{log['user']}`) — "
                        f"_{log['timestamp'][:19].replace('T', ' ')}_"
                    )
                    st.markdown(f"**Q:** {log['question']}")
                    st.markdown(f"**A:** {log['answer']}")
                    if log.get("sources"):
                        st.caption(f"📄 Sources: {', '.join(log['sources'])}")

            if st.button("🗑️ Clear All Logs"):
                with open(LOGS_FILE, "w") as f:
                    json.dump([], f)
                st.rerun()

    # ---------------- Tab 4: Manage Users ----------------
    with tab4:
        st.subheader("Manage Users")
        users = load_users()

        st.markdown("##### Current Users")
        for uname, info in users.items():
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            c1.write(f"**{uname}**")
            c2.write(info["name"])
            c3.write(f"`{info['role']}`")
            if uname != st.session_state.username:
                if c4.button("🗑️", key=f"deluser_{uname}"):
                    del users[uname]
                    save_users(users)
                    st.rerun()

        st.divider()
        st.markdown("##### Add New User")
        with st.form("add_user_form"):
            new_username = st.text_input("Username")
            new_name = st.text_input("Full Name")
            new_password = st.text_input("Password", type="password")
            new_role = st.selectbox("Role", ["employee", "hr"])
            submitted = st.form_submit_button("Add User")
            if submitted:
                if not new_username or not new_password:
                    st.error("Username and password are required.")
                elif new_username in users:
                    st.error("Username already exists.")
                else:
                    users[new_username] = {
                        "password": new_password,
                        "role": new_role,
                        "name": new_name or new_username,
                    }
                    save_users(users)
                    st.success(f"User '{new_username}' added.")
                    st.rerun()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    auto_index_default_documents()

    if not st.session_state.get("logged_in"):
        login_screen()
        return

    if st.session_state.role == "employee":
        employee_dashboard()
    elif st.session_state.role == "hr":
        hr_dashboard()


if __name__ == "__main__":
    main()
