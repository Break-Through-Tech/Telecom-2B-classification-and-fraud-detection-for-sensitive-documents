"""
ID fraud-detection agent (LangChain + a local Ollama model), with conversation memory.

DJ's flow (Nov 10 call: one synchronous call) and where each step is:
  STEP 1  user uploads a document in the GUI     -> app.py (Streamlit page)
  STEP 2  extract features right away            -> app.py calls fraud_tool.features_from_path()
  STEP 3  agent orchestrator gets the document   -> build_agent()  (LangChain create_agent)
  STEP 4  the LLM does tool calling              -> classify_document()  (GUI)  /  check_document()  (command line)
  STEP 5  tool invokes our trained classifier    -> fraud_tool.classify_features()
  STEP 6  genuine / fake decision                -> fraud_tool.decide()  (approve / review / reject)
DJ also said feature extraction can live inside the tool instead: that is check_document() below.

MEMORY: the agent keeps the whole conversation per thread_id (LangGraph checkpointer), so
follow-up questions work: "why was it flagged?", "what was the probability?",
"which of the two was more suspicious?", "how many documents have I checked?".

    python agent.py --chat                        # chat with memory (paste image paths or ask questions)
    python agent.py path/to/document.jpg          # check one document
    python agent.py doc.jpg --model qwen2.5:7b    # use a different Ollama model
    streamlit run app.py                          # the GUI (also has follow-up chat)
"""
import argparse
import json
import os
import time

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from fraud_tool import classify_features, decide, document_details, infer, load_bundle, log_result, usage_summary

# DJ: the system prompt gives the agent its "role, goal or mission".
# Item 3: the decision thresholds are written into the LLM's context, so it reasons from them.
def system_prompt():
    b = load_bundle()
    return f"""You are an identity-document verification agent in a telecom customer-onboarding flow.

Decision rule (from our tests on 960 documents, approved by our advisor):
- probability_fake below {b['t_approve']:.3f}: APPROVE
- probability_fake from {b['t_approve']:.3f} to {b['t_reject']:.3f}: HUMAN_REVIEW
- probability_fake above {b['t_reject']:.3f}: REJECT

Documents are verified before you see them; their results are already in this conversation.
For follow-up questions ("why?", "what was the probability?", "compare the two documents"), answer from
those earlier results. Never invent a document_id.

For ANY question about how many documents were checked, or which ones (names, decisions, times), call
documents_checked. It reads the permanent log, which also includes documents from earlier conversations.
Use minutes=60 for "the last hour", minutes=5 for "the last 5 minutes", and minutes=1440 for "today" or
"so far".

If the user asks about a document that is not in this conversation (for example one checked before a new
conversation started), call earlier_document with its file name, or call documents_checked first to find it.

Rules: you cannot see the images. Only use numbers that appear in tool results. When explaining a result, use
the top features: describe what looked unusual, never guess a physical cause (such as a stain or damage).
Use the plain-language text of a feature. Give feature names only if the user asks for technical details.
Feature contributions are model scores, not percentages: never write them with a % sign.
If a tool returns an error, ask the customer to re-upload a clear JPG or PNG photo of the document."""


# Item 4: one LLM call per new document. The classifier already ran in code, so the LLM gets the
# probability, thresholds and top features and returns everything in one JSON answer.
VERIFY_PROMPT = """You check identity documents. You get a JSON result from a fraud classifier.
Apply this decision rule to probability_fake:
- below approve_below: APPROVE
- from approve_below to reject_above: HUMAN_REVIEW
- above reject_above: REJECT

Reply with JSON only, with these keys:
"decision": "APPROVE", "HUMAN_REVIEW" or "REJECT"
"reason_user": one or two plain sentences for the customer service agent.
  If the decision is APPROVE: say no strong signs of editing were found. Do not list problems.
  If HUMAN_REVIEW or REJECT: describe what looked unusual, using the "user" text of the top features.
  Never guess a physical cause and never mention feature names.
"reason_technical": one or two sentences for developers that name the top features and their contributions.
Only use numbers that appear in the input."""


def code_reason(result):
    """A plain explanation built in code from the classifier result. Used when the LLM is off or unreachable,
    when its decision disagrees with the threshold check, and for every APPROVE (so an approval never lists
    problems, which llama3.1 did on Dec 8)."""
    p, t = result["probability_fake"], result["thresholds"]
    seen = []
    for f in result.get("top_features", []):
        if f["user"] not in seen:
            seen.append(f["user"])
    unusual = "; ".join(seen) if seen else "no single area stood out"
    if result["decision"] == "APPROVE":
        return (f"No strong signs of editing were found. The fake probability ({p:.1%}) is below the "
                f"approve threshold ({t['approve_below']:.1%}).")
    if result["decision"] == "REJECT":
        return (f"This document is likely edited: the fake probability ({p:.1%}) is above the reject "
                f"threshold ({t['reject_above']:.1%}). What looked unusual: {unusual}.")
    return (f"A person should check this document: the fake probability ({p:.1%}) is between the approve "
            f"({t['approve_below']:.1%}) and reject ({t['reject_above']:.1%}) thresholds. "
            f"What looked unusual: {unusual}.")


def code_reason_technical(result):
    feats = ", ".join(f"{f['name']} (+{f['contribution']})" for f in result.get("top_features", []))
    return (f"p(fake) = {result['probability_fake']}; top contributions toward fake: {feats or 'none'}.")


def verify_once(model_name, result):
    """One LLM call -> (answer dict, Ollama metrics). The code's decision is a check:
    if the LLM applies the thresholds wrongly, the code's decision is used and the mismatch is flagged."""
    llm = ChatOllama(model=model_name, temperature=0, format="json")
    payload = {k: result[k] for k in ("probability_fake", "thresholds", "top_features")}
    payload["top_features"] = [{"user": f["user"], "name": f["name"], "contribution": f["contribution"]}
                               for f in result["top_features"]]
    t0 = time.perf_counter()
    msg = llm.invoke([("system", VERIFY_PROMPT), ("human", json.dumps(payload))])
    llm_s = time.perf_counter() - t0
    try:
        out = json.loads(msg.content)
    except (TypeError, ValueError):
        out = {}
    code_decision = result["decision"]
    llm_decision = str(out.get("decision", "")).upper()
    out["llm_decision"] = llm_decision
    out["decision"] = code_decision
    out["decision_checked"] = llm_decision == code_decision      # False = LLM misapplied the thresholds
    # The explanation must match the decision that is shown. If the LLM misapplied the thresholds, its text
    # was written for the wrong decision, so the code's explanation is used instead (and flagged in the GUI).
    out["reason_replaced"] = (not out["decision_checked"] or code_decision == "APPROVE"
                              or not str(out.get("reason_user", "")).strip())
    if out["reason_replaced"]:
        out["reason_user"] = code_reason(result)
    if not out["decision_checked"] or not str(out.get("reason_technical", "")).strip():
        out["reason_technical"] = code_reason_technical(result)
    meta = msg.response_metadata or {}
    metrics = {"llm_s": round(llm_s, 3),
               "ollama_total_s": round(meta.get("total_duration", 0) / 1e9, 3),
               "input_tokens": meta.get("prompt_eval_count"), "output_tokens": meta.get("eval_count")}
    return out, metrics


def remember(agent, thread_id, name, result, answer):
    """Put a single-call verification into the chat agent's memory, so follow-up questions still work."""
    summary = {"file": name, "decision": answer["decision"], "probability_fake": result["probability_fake"],
               "top_features": [f["user"] for f in result["top_features"]],
               "reason": answer.get("reason_user", "")}
    # as_node="model": record it as the model's own finished answer, so the thread is left with nothing
    # pending and several uploads in a row are each added cleanly
    agent.update_state({"configurable": {"thread_id": thread_id}},
                       {"messages": [HumanMessage(f"A customer uploaded '{name}'. Verify it."),
                                     AIMessage(json.dumps(summary))]},
                       as_node="model")


# STEP 2 -> STEP 5 hand-off for the GUI: the app extracts features first and stores them here,
# so the LLM only passes a short document id instead of 295 numbers.
FEATURE_STORE = {}


# STEP 4 -> STEP 5 (GUI version): features were already extracted by the app.
@tool
def classify_document(document_id: str) -> str:
    """Classify an uploaded identity document (passport, driver's license or national ID) as genuine
    or fake. Its features were already extracted. Input: the document_id. Returns JSON with the
    decision (APPROVE, HUMAN_REVIEW or REJECT) and the probability that the document is fake."""
    item = FEATURE_STORE.get(document_id)
    if item is None:
        return json.dumps({"document_id": document_id, "error": "Unknown document_id."})
    feats, name = item
    return json.dumps(classify_features(feats, name))


# Item 5: usage questions ("how many documents in the last hour?") come from our own log.
@tool
def documents_checked(minutes: int = 60) -> str:
    """Count and list the documents checked in the last `minutes` minutes: total, count by decision,
    average time per document (latency), documents per minute (throughput), and the most recent documents (file name, decision, time). Use for questions
    like 'how many documents were checked in the last hour?' or 'which documents did we check?'."""
    return json.dumps(usage_summary(int(minutes)))


# Long-term memory: details of any earlier document, also from previous conversations.
@tool
def earlier_document(file_name: str) -> str:
    """Look up the saved result of an earlier document by (part of) its file name, also from previous
    conversations: decision, probability, top features and the explanation. Use for 'why was <file> flagged?'
    when that document is not in the current conversation."""
    hits = document_details(file_name)
    return json.dumps(hits if hits else {"error": f"No saved document matching '{file_name}'."})


# STEP 4 -> STEP 5 (command-line version): DJ's other option, feature extraction inside the tool.
@tool
def check_document(path: str) -> str:
    """Check whether an uploaded identity document image (passport, driver's license or national ID)
    is genuine or fake. Input: the file path of the image. Returns JSON with the decision
    (APPROVE, HUMAN_REVIEW or REJECT) and the probability that the document is fake."""
    return json.dumps(infer(path))


# STEP 3: the agent orchestrator. Same as DJ's example: get a reference to the LLM, then pass it
# to create_agent with our tool. Ollama instead of Gemini (free, runs locally).
# The checkpointer is the agent's MEMORY: it stores each conversation (thread_id) between calls.
def build_agent(model_name, tool_fn=None):
    """GUI: tool_fn=None -> follow-up agent with only the usage tool (documents are verified before the chat).
    Command line: pass check_document so the agent can verify file paths itself."""
    llm = ChatOllama(model=model_name, temperature=0)  # temperature 0 = same answer every time
    tools = [documents_checked, earlier_document] + ([tool_fn] if tool_fn else [])
    return create_agent(model=llm, tools=tools, system_prompt=system_prompt(),
                        checkpointer=InMemorySaver())


def ask(agent, text, thread_id="default"):
    """Send one message in a conversation. Same thread_id = the agent remembers earlier messages.
    Returns (agent's answer, list of classifier results produced in THIS turn)."""
    result = agent.invoke({"messages": [("human", text)]},
                          config={"configurable": {"thread_id": thread_id}})
    msgs = result["messages"]
    last_human = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    tool_results = []
    for m in msgs[last_human + 1:]:
        if isinstance(m, ToolMessage):
            try:
                tool_results.append(json.loads(m.content))
            except (TypeError, ValueError):
                pass
    return msgs[-1].content, tool_results


# STEPS 3-6 for one document, by file path (command line).
def run(agent, path, thread_id="default"):
    answer, results = ask(agent, f"A customer uploaded this document: {path}. Verify it.", thread_id)
    if results:
        log_result(results[-1], results[-1].get("timing_s"))
    return answer


# STEPS 3-6 for one document whose features the GUI already extracted (synchronous call).
def run_by_id(agent, document_id, name="document", thread_id="default"):
    answer, results = ask(agent, f"A customer uploaded a new document '{name}' with document_id "
                                 f"{document_id}. Verify it.", thread_id)
    return answer, (results[-1] if results else None)


def chat(agent):
    """Command-line chat with memory. Paste an image path to check it, or ask a follow-up question."""
    print("Chat with the verification agent (it remembers this conversation).")
    print("Paste an image path to check it, or ask a question. Type 'quit' to stop.\n")
    while True:
        text = input("You: ").strip().strip('"')
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue
        if os.path.isfile(text):   # a bare path = "please check this document"
            text = f"A customer uploaded this document: {text}. Verify it."
        print("Agent:", ask(agent, text, thread_id="cli")[0], "\n")


# Optional: stand-in for an upload event queue (DJ: only needed at large scale).
def watch(agent, folder, interval=2.0):
    print(f"Watching {folder} for uploads (Ctrl+C to stop)...")
    seen = set(os.listdir(folder))
    while True:
        for name in sorted(set(os.listdir(folder)) - seen):
            seen.add(name)
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                print(f"\n=== New upload: {name} ===")
                print(run(agent, os.path.join(folder, name), thread_id="watch"))
        time.sleep(interval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="document image(s) to check")
    ap.add_argument("--chat", action="store_true", help="chat with memory")
    ap.add_argument("--watch", help="folder to watch for new uploads")
    ap.add_argument("--model", default="llama3.1", help="Ollama model that supports tool calling")
    args = ap.parse_args()

    agent = build_agent(args.model, tool_fn=check_document)
    for p in args.paths:
        print(f"\n=== {p} ===")
        print(run(agent, p))
    if args.chat:
        chat(agent)
    elif args.watch:
        watch(agent, args.watch)
    elif not args.paths:
        ap.print_help()