import streamlit as st
import pandas as pd
import plotly.express as px
import os
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# .env फाइल से API Key लोड करें
load_dotenv()

st.set_page_config(
    page_title="Talk to Your Business - AI Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Talk to Your Business")
st.subheader("Autonomous AI Business Data Analyst (Powered by Groq Qwen3.8-27B)")

# Groq AI मॉडल सेटअप
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("❌ GROQ_API_KEY नहीं मिली! कृपया अपनी .env फाइल चेक करें।")
    st.stop()

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="qwen/qwen3.8-27b",
    temperature=0
)

# Chat History और Summary को सेव रखने के लिए session_state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "exec_summary" not in st.session_state:
    st.session_state.exec_summary = None

def generate_html_report(messages, summary_text, filename):
    """पूरी चैट और चार्ट को एक डाउनलोड होने वाली HTML रिपोर्ट में बदलने के लिए"""
    html = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>AI Business Report - {filename}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 30px; color: #222; line-height: 1.6; }}
            h1 {{ color: #1f4e78; border-bottom: 2px solid #1f4e78; padding-bottom: 8px; }}
            .summary {{ background: #f0f6fc; padding: 15px; border-left: 4px solid #1f4e78; margin-bottom: 25px; }}
            .msg-user {{ background: #e8f5e9; padding: 10px 15px; border-radius: 6px; margin-top: 15px; font-weight: bold; }}
            .msg-ai {{ background: #f9f9f9; padding: 12px 15px; border-radius: 6px; border: 1px solid #ddd; margin-top: 8px; }}
        </style>
    </head>
    <body>
        <h1>📊 Talk to Your Business - AI Analyst Report</h1>
        <p><strong>Dataset:</strong> {filename}</p>
    """
    if summary_text:
        html += f"<div class='summary'><h3>⚡ Executive Summary</h3><p>{summary_text.replace(chr(10), '<br>')}</p></div>"

    for msg in messages:
        if msg["role"] == "user":
            html += f"<div class='msg-user'>🧑‍💼 Question: {msg['content']}</div>"
        else:
            html += f"<div class='msg-ai'>🤖 AI Insight: {msg['content'].replace(chr(10), '<br>')}"
            if msg.get("fig") is not None:
                html += msg["fig"].to_html(full_html=False, include_plotlyjs="cdn")
            html += "</div>"

    html += "</body></html>"
    return html

def extract_code(text):
    """AI के जवाब में से सिर्फ Python कोड निकालने के लिए"""
    match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

def generate_executive_summary(df):
    """डेटा का ओवरव्यू पढ़कर अपने आप 4 मुख्य बिजनेस इनसाइट्स निकालना"""
    stats = df.describe(include="all").to_string()
    columns_info = ", ".join(df.columns)
    prompt = f"""
You are a Senior Business Analyst.
Analyze this dataset summary and give a crisp Executive Summary in simple Hindi + English (Hinglish).
Include 3-4 bullet points covering:
- Key totals/averages
- Top performing categories/products/cities (if available)
- One actionable business recommendation

Columns: {columns_info}
Summary Statistics:
{stats}
"""
    response = llm.invoke(prompt)
    return response.content

def run_ai_analyst(df, question):
    """डेटा का स्कीमा पढ़कर AI से Python कोड लिखवाना और खुद रन करना"""
    columns_info = "\n".join([f"- {col} ({dtype})" for col, dtype in zip(df.columns, df.dtypes)])
    sample_data = df.head(3).to_string()

    prompt = f"""
You are an expert Python Data Analyst.
A user has uploaded a pandas DataFrame named `df` with these columns:
{columns_info}

Here are the first 3 rows of `df`:
{sample_data}

User Question: "{question}"

Write Python code using pandas and plotly.express (as `px`) to answer the question.
Rules:
1. Store your final text answer/summary in a variable named `answer` (a clear, helpful string in the same language as the user's question).
2. If a chart or graph makes sense for this question, create a Plotly figure and store it in a variable named `fig`. Otherwise set `fig = None`.
3. Do NOT read any files or use `input()`. Use the existing `df` DataFrame directly.
4. Return ONLY the Python code inside a ```python ... ``` block.
"""
    error_msg = None
    code = ""

    for attempt in range(3):
        if error_msg:
            retry_prompt = f"{prompt}\n\nYour previous code failed with this error:\n{error_msg}\nFix the code and return ONLY the corrected Python code inside a ```python ... ``` block."
            response = llm.invoke(retry_prompt)
        else:
            response = llm.invoke(prompt)

        code = extract_code(response.content)
        local_vars = {"df": df.copy(), "pd": pd, "px": px, "answer": "", "fig": None}

        try:
            exec(code, {}, local_vars)
            return local_vars.get("answer", ""), local_vars.get("fig", None), code, None
        except Exception as e:
            error_msg = str(e)

    return None, None, code, error_msg

# साइडबार
with st.sidebar:
    st.header("1. Upload Your Data")
    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.exec_summary = None
        st.rerun()
    st.info("Supported formats: .csv, .xlsx")

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success(f"Successfully loaded: **{uploaded_file.name}**")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        with st.expander("🔍 Data Preview (First 10 Rows)"):
            st.dataframe(df.head(10), width="stretch")

        # नया फीचर: Auto Executive Summary और Download Report
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("⚡ Generate Executive Summary", use_container_width=True):
                with st.spinner("AI पूरे डेटा का निचोड़ निकाल रहा है..."):
                    st.session_state.exec_summary = generate_executive_summary(df)

        with btn_col2:
            if st.session_state.messages or st.session_state.exec_summary:
                report_html = generate_html_report(
                    st.session_state.messages,
                    st.session_state.exec_summary,
                    uploaded_file.name
                )
                st.download_button(
                    label="📥 Download Full Report (HTML)",
                    data=report_html,
                    file_name=f"AI_Report_{uploaded_file.name.split('.')[0]}.html",
                    mime="text/html",
                    use_container_width=True
                )

        if st.session_state.exec_summary:
            st.info(st.session_state.exec_summary)

        st.markdown("---")
        st.header("2. Chat With Your Data")

        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("fig") is not None:
                    st.plotly_chart(msg["fig"], width="stretch", key=f"chart_{i}")
                if msg.get("code"):
                    with st.expander("🧠 View AI-Generated Python Code"):
                        st.code(msg["code"], language="python")

        user_question = st.chat_input("अपना सवाल पूछें... (जैसे: City wise sales ka chart banao)")

        if user_question:
            st.session_state.messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.write(user_question)

            with st.chat_message("assistant"):
                with st.spinner("AI डेटा एनालाइज कर रहा है..."):
                    answer, fig, code, err = run_ai_analyst(df, user_question)

                if err:
                    error_text = f"माफ करना, 3 कोशिशों के बाद भी एरर आ गया: {err}"
                    st.error(error_text)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_text,
                        "code": code
                    })
                else:
                    st.write(answer)
                    if fig is not None:
                        st.plotly_chart(fig, width="stretch", key=f"chart_{len(st.session_state.messages)}")
                    with st.expander("🧠 View AI-Generated Python Code"):
                        st.code(code, language="python")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "fig": fig,
                        "code": code
                    })

    except Exception as e:
        st.error(f"Error loading file: {e}")
else:
    st.info("👈 कृपया साइडबार से कोई CSV या Excel फाइल अपलोड करके शुरुआत करें।")