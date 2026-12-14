# AI Fraud-Detection Agent

**Break Through Tech AI Studio, Fall 2026 · Verizon, Telecom-2B**
Built by Kasish Jain, with December updates by Drashti Shah, following our advisor DJ's feedback.

Setup, run instructions and results are in the main [README](../README.md#-ai-agent). This page describes how the agent is built.

## Flow

```
GUI upload -> extract features -> LightGBM p(fake) -> thresholds decide -> one LLM call explains -> APPROVE / HUMAN_REVIEW / REJECT
                                                                                 -> follow-up chat with memory
```

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit GUI: upload one or more JPG, PNG or PDF files, see the decision, the reason and each step with its timing, then ask follow-up questions |
| `agent.py` | `verify_once`: one Ollama call (JSON output) per document, checked against the thresholds. `remember`: adds the result to the chat memory. `build_agent`: LangChain `create_agent` with a LangGraph `InMemorySaver` (one thread per conversation) and two tools, `documents_checked` (usage log) and `earlier_document` (results from earlier conversations). Command line: `check_document` runs the whole check from a file path |
| `fraud_tool.py` | Loads `fraud_model_v2.joblib`, adds the training noise, extracts features, predicts p(fake), applies the thresholds (`decide`), and writes `usage_log.csv` and `results_log.jsonl` |
| `fraud_features.py` | The notebook's 295-feature extraction, so the agent computes exactly what the model was trained on |
| `feature_info.py` | A name and two descriptions (technical and plain language) for every feature, and the top 3 features behind each score |
| `fraud_model_v2.joblib` | The final LightGBM model from `notebooks/binary_classification.ipynb` section 10, with the thresholds (approve below 0.057, reject above 0.718) |

## Design decisions

- **The code decides, the LLM explains.** The LLM applies the thresholds written into its prompt, but the code's decision is always the one shown. If the two differ, the mismatch is flagged and the explanation is rebuilt in code so it matches the decision
- **One LLM call per document.** The classifier runs first in code, so the LLM only turns the result into an explanation. This is faster and more reliable than letting the LLM decide when to call a tool
- **Explanations from the model itself.** The reason is built from the 3 features that pushed this document's score toward "fake", described in plain language without guessing a physical cause
- **Local LLM (Ollama).** Free, and customer identity documents are never sent to a third-party API
- **Swappable classifier.** To use an improved model, export a new bundle from the notebook and replace `fraud_model_v2.joblib` (and `fraud_features.py` if the features changed). The agent and GUI don't change

## Contributions

- **Kasish Jain:** the agent (LangChain + Ollama + classifier tool), the three-outcome thresholds and model export, conversation memory, the Streamlit GUI, the command-line chat, and the December merge with the final model, testing fixes and documentation
- **Drashti Shah:** one LLM call with the thresholds in the prompt and a code check, top-3 feature explanations, the usage log, multiple uploads, and the long-term lookup of earlier documents
