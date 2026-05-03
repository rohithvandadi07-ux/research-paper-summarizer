import streamlit as st
import PyPDF2
from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

st.set_page_config(page_title="📄 Research Paper Summarizer", layout="wide")
st.title("📄 AI Research Paper Summarizer")
st.markdown("### Upload multiple research papers and get instant AI-powered insights")

def extract_text(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def summarize(text, filename):
    prompt = f"""You are an expert research assistant. Analyze this research paper and provide:

1. 📌 **Title & Authors** (if found)
2. 🎯 **Problem Statement** - What problem does this paper solve?
3. 🔬 **Methodology** - How did they solve it?
4. 📊 **Key Results** - What were the main findings?
5. 💡 **Contributions** - What is novel/new about this work?
6. ⚠️ **Limitations** - What are the weaknesses?
7. 🚀 **Future Work** - What do the authors suggest next?

Paper: {filename}
Content: {text[:8000]}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def answer_question(papers, question):
    combined = "\n\n---NEXT PAPER---\n\n".join(
        [f"Paper: {name}\n{text[:4000]}" for name, text in papers.items()]
    )
    prompt = f"""Based on these research papers, answer the following question clearly:

Question: {question}

Papers:
{combined}

If comparing papers, clearly mention which paper says what."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# Session state
if "papers" not in st.session_state:
    st.session_state.papers = {}
if "summaries" not in st.session_state:
    st.session_state.summaries = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Upload multiple PDFs
uploaded_files = st.file_uploader(
    "📂 Upload Research Papers (PDF) — you can select multiple!",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        if uploaded_file.name not in st.session_state.papers:
            with st.spinner(f"📖 Reading {uploaded_file.name}..."):
                text = extract_text(uploaded_file)
                st.session_state.papers[uploaded_file.name] = text
                st.success(f"✅ {uploaded_file.name} — {len(text)} characters extracted")

    st.markdown(f"## 📚 {len(st.session_state.papers)} Paper(s) Loaded")

    if st.button("🧠 Summarize All Papers", use_container_width=True):
        for filename, text in st.session_state.papers.items():
            if filename not in st.session_state.summaries:
                with st.spinner(f"🤖 Analyzing {filename}..."):
                    st.session_state.summaries[filename] = summarize(text, filename)
        st.success("✅ All papers summarized!")

    if st.session_state.summaries:
        st.markdown("## 📋 Summaries")
        tabs = st.tabs(list(st.session_state.summaries.keys()))
        for tab, (filename, summary) in zip(tabs, st.session_state.summaries.items()):
            with tab:
                st.markdown(summary)

    if st.session_state.papers:
        st.markdown("---")
        st.markdown("## 💬 Ask Questions Across All Papers")
        if len(st.session_state.papers) > 1:
            st.info("💡 Ask comparative questions like 'Which paper has better accuracy?' or 'Compare the methodologies'")
        question = st.text_input("Ask anything about the paper(s)...", placeholder="e.g. What dataset did they use?")
        if st.button("🔍 Get Answer") and question:
            with st.spinner("🤖 Finding answer..."):
                answer = answer_question(st.session_state.papers, question)
                st.session_state.chat_history.append((question, answer))
        if st.session_state.chat_history:
            for q, a in reversed(st.session_state.chat_history):
                st.markdown(f"**🙋 You:** {q}")
                st.markdown(f"**🤖 AI:** {a}")
                st.markdown("---")
else:
    st.info("👆 Upload one or more research paper PDFs to get started!")
    st.markdown("""
    **What this tool does:**
    - 📌 Extracts key info from any research paper
    - 🎯 Identifies problem, methodology, results & contributions
    - 📚 Supports multiple PDFs at once with tabbed summaries
    - 💬 Ask questions across all uploaded papers
    - ⚡ Powered by Groq + LLaMA 3 (ultra fast & free!)
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("Built by **Rohith V** | [🔗 LinkedIn](https://www.linkedin.com/in/rohithv0507/)")
