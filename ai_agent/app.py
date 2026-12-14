"""
GUI for the ID fraud agent (Streamlit, runs locally), with follow-up chat and memory.

    streamlit run app.py

DJ's synchronous flow, one click per document:
  STEP 1  upload the document                 (this page)
  STEP 2  extract features right away         (fraud_tool.features_from_path)
  STEP 3  hand off to the agent orchestrator  (LangChain agent from agent.py)
  STEP 4  the LLM calls the classifier tool   (agent.classify_document)
  STEP 5  the tool runs our trained model     (fraud_tool.classify_features)
  STEP 6  decision + explanation shown here   (APPROVE / HUMAN_REVIEW / REJECT)
Then ask follow-up questions in the chat box: the agent remembers this conversation.
"""
import os
import tempfile
import time
import uuid

import streamlit as st

from agent import FEATURE_STORE, ask, build_agent, code_reason, code_reason_technical, remember, verify_once
from fraud_tool import classify_features, features_from_path, load_bundle, log_result

st.set_page_config(page_title="ID Document Verification", page_icon="🪪", layout="centered")

DECISION_STYLE = {
    "APPROVE": ("success", "✅ Approved: the document looks genuine"),
    "HUMAN_REVIEW": ("warning", "🟡 Sent to human review: the model isn't confident enough"),
    "REJECT": ("error", "⛔ Rejected: the document is likely fake"),
}

ss = st.session_state
ss.setdefault("thread_id", uuid.uuid4().hex[:8])   # one conversation = one memory thread
ss.setdefault("chat", [])                          # what the page shows
ss.setdefault("upload_key", 0)                     # bump to clear the uploader


@st.cache_resource
def get_agent(model_name):
    # the agent keeps a separate memory per thread_id, so each browser session has its own conversation
    return build_agent(model_name)   # follow-up chat: usage tool only, documents are verified below


def save_upload(uploaded):
    """STEP 1: save the upload to a temp file. PDFs: render the first page as an image."""
    suffix = os.path.splitext(uploaded.name)[1].lower()
    data = uploaded.getvalue()
    if suffix == ".pdf":
        try:
            import fitz  # pymupdf
        except ImportError:
            st.error("PDF support needs `pip install pymupdf`. Upload a JPG or PNG instead.")
            st.stop()
        page = fitz.open(stream=data, filetype="pdf")[0]
        data, suffix = page.get_pixmap(dpi=200).tobytes("png"), ".png"
    path = os.path.join(tempfile.gettempdir(), f"upload_{uuid.uuid4().hex[:8]}{suffix}")
    with open(path, "wb") as f:
        f.write(data)
    return path


def show_decision(result):
    if "error" in result:
        st.error(result["error"])
        return
    kind, text = DECISION_STYLE[result["decision"]]
    getattr(st, kind)(text)
    c1, c2 = st.columns(2)
    c1.metric("Probability fake", f"{result['probability_fake']:.0%}")
    c2.metric("Decision", result["decision"].replace("_", " ").title())


def show_message(msg):
    with st.chat_message(msg["role"]):
        if msg.get("image"):
            st.image(msg["image"], width=320)
        if msg.get("result"):
            show_decision(msg["result"])
        if msg.get("content"):
            st.markdown(msg["content"].replace("\n", "  \n"))  # keep the LLM's line breaks
        if msg.get("steps"):
            with st.expander("How the agent got this"):
                for s in msg["steps"]:
                    st.write(s)
                res = msg.get("result") or {}
                if res.get("top_features"):
                    st.write("**Top features behind this score (developer view)**")
                    st.table([{"feature": f["name"], "value": f["value"], "contribution": f["contribution"],
                               "meaning": f["tech"]} for f in res["top_features"]])
                if res.get("reason_technical"):
                    st.caption(res["reason_technical"])
                if res:
                    st.json(res)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle("Use the LLM agent", value=True,
                        help="Off = call the classifier directly (no explanations, no follow-up chat).")
    model_name = st.text_input("Ollama model", value="llama3.1", disabled=not use_llm)
    try:
        b = load_bundle()
        st.caption(f"Classifier: **{b['model_name']}**")
        st.caption(f"Approve if p(fake) < {b['t_approve']:.3f}  \nReject if p(fake) > {b['t_reject']:.3f}  \n"
                   "Human review in between")
    except FileNotFoundError:
        st.error("fraud_model_v2.joblib not found. Put it next to app.py (see README step 1).")
        st.stop()
    st.divider()
    st.caption("New conversation clears the chat. Every checked document stays in the log, so the agent "
               "can still look it up by name.")
    if st.button("🗑️ New conversation", width="stretch"):
        ss.thread_id, ss.chat = uuid.uuid4().hex[:8], []   # new thread = fresh memory
        st.rerun()

# ---------------- main page ----------------
st.title("🪪 ID Document Verification")
st.write("Upload one or more passports, driver's licenses or national IDs. Then ask follow-up questions "
         "below: the agent remembers this conversation, and the usage log keeps every document checked.")

with st.container(border=True):
    uploads = st.file_uploader("Document images (you can select several)", type=["jpg", "jpeg", "png", "pdf"],
                               accept_multiple_files=True, key=f"upload_{ss.upload_key}")
    verify = st.button(f"Verify {len(uploads)} document{'s' if len(uploads) != 1 else ''}" if uploads
                       else "Verify documents", type="primary", width="stretch", disabled=not uploads)

for msg in ss.chat:
    show_message(msg)

# ---------- a new document: DJ's synchronous flow, one LLM call ----------
if verify and uploads:
    for i, uploaded in enumerate(uploads, 1):          # one document at a time, same flow for each
        path = save_upload(uploaded)
        ss.chat.append({"role": "user", "content": f"Uploaded **{uploaded.name}**", "image": path})
        steps, timing = ["**Step 1** Upload received"], {}
        with st.spinner(f"Verifying {uploaded.name} ({i}/{len(uploads)})..."):
            t0 = time.perf_counter()
            feats, err = features_from_path(path)          # STEP 2: features first, synchronously
            timing["features"] = round(time.perf_counter() - t0, 3)
            if err:
                ss.chat.append({"role": "assistant", "content": f"**{uploaded.name}**: {err}"})
                continue
            steps.append(f"**Step 2** Extracted {feats.shape[1]} features ({timing['features']:.2f}s)")
            doc_id = uuid.uuid4().hex[:8]
            FEATURE_STORE[doc_id] = (feats, uploaded.name)  # kept so follow-ups can re-check it

            result = classify_features(feats, uploaded.name)  # STEP 5: classifier (no image goes to the LLM)
            timing["model"] = result.get("timing_s", {}).get("model", 0)
            steps.append(f"**Step 5** Classifier scored the document ({timing['model']:.3f}s)")

            answer = None
            if use_llm and "error" not in result:           # STEPS 3-4 + 6: one LLM call (item 4)
                try:
                    llm_out, metrics = verify_once(model_name, result)
                    timing["llm"] = metrics["llm_s"]
                    steps.append(f"**Step 6** One LLM call ({model_name}): {metrics['llm_s']:.2f}s, "
                                 f"{metrics['input_tokens']} input / {metrics['output_tokens']} output tokens")
                    if not llm_out["decision_checked"]:
                        steps.append(f"⚠️ The LLM said {llm_out['llm_decision'] or 'nothing'}; the threshold check "
                                     f"says {llm_out['decision']}, so the checked decision and a matching "
                                     "explanation are shown")
                    answer = llm_out.get("reason_user", "")
                    result["reason_user"] = answer
                    result["reason_technical"] = llm_out.get("reason_technical", "")
                    remember(get_agent(model_name), ss.thread_id, uploaded.name, result, llm_out)
                except Exception as e:  # Ollama not running, model not pulled, etc.
                    steps.append(f"⚠️ LLM unavailable ({type(e).__name__}); showing the classifier result "
                                 "with an explanation built in code")
            if answer is None and "error" not in result:    # LLM off or unreachable: still explain the result
                answer = code_reason(result)
                result["reason_user"] = answer
                result["reason_technical"] = code_reason_technical(result)
            total = sum(timing.values())
            steps.append(f"**Timing** features {timing['features']:.2f}s · model {timing['model']:.3f}s · "
                         f"LLM {timing.get('llm', 0):.2f}s · total {total:.2f}s")
            log_result(result, timing)                       # item 5: usage log
        ss.chat.append({"role": "assistant", "content": answer, "result": result, "steps": steps})

    ss.upload_key += 1                                   # clear the uploader
    st.rerun()

# ---------- follow-up questions: same thread_id = the agent remembers ----------
question = st.chat_input("Ask a follow-up, e.g. 'Why was it flagged?' or 'Which one was more suspicious?'",
                         disabled=not use_llm)
if question:
    ss.chat.append({"role": "user", "content": question})
    with st.spinner("Thinking..."):
        try:
            answer, results = ask(get_agent(model_name), question, ss.thread_id)
            msg = {"role": "assistant", "content": answer}
            docs = [r for r in results if "decision" in r]   # usage-tool results are not document results
            if docs:
                msg["result"] = docs[-1]
        except Exception as e:
            msg = {"role": "assistant", "content": f"⚠️ The LLM isn't reachable ({type(e).__name__}). "
                                                   "Open the Ollama app and try again."}
    ss.chat.append(msg)
    st.rerun()