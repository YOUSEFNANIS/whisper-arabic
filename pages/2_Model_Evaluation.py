import json

import pandas as pd
import streamlit as st

WHISPER_STATE = (
    "whisper_weights/whisper-large-v3-turbo-sada22-decoder/"
    "checkpoint-3300/trainer_state.json"
)


@st.cache_data
def load_log(path):
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    return state, pd.DataFrame(state["log_history"])


st.set_page_config(page_title="Model Evaluation", page_icon="📊")
st.title("📊 Model Evaluation & Metrics")

# ---------------- Whisper ----------------
st.header("Whisper large-v3-turbo (decoder fine-tuned on SADA22)")

state, log = load_log(WHISPER_STATE)
evals = log.dropna(subset=["eval_wer"]).set_index("step")
best = evals.loc[evals["eval_wer"].idxmin()]
last = evals.iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best WER", f"{best['eval_wer']:.2f}%", f"step {best.name}")
c2.metric("Best CER", f"{evals['eval_cer'].min():.2f}%")
c3.metric("Final WER", f"{last['eval_wer']:.2f}%", f"step {last.name}")
c4.metric("Steps", f"{state['global_step']} / {state['max_steps']}")

st.caption(
    "Evaluated every 100 steps on 100 validation clips, "
    "after Arabic text normalization. Greedy decoding."
)

st.subheader("WER / CER over training")
st.line_chart(evals[["eval_wer", "eval_cer"]])

st.subheader("Validation loss")
st.line_chart(evals[["eval_loss"]])

with st.expander("Full evaluation log"):
    st.dataframe(
        evals[["eval_loss", "eval_wer", "eval_cer"]].round(4),
        use_container_width=True,
    )

# ---------------- Original vs fine-tuned ----------------
st.header("Original vs fine-tuned Whisper (25 December 2026)")
st.markdown(
    """
| Set | Original WER | Fine-tuned WER | Original CER | Fine-tuned CER |
|---|---|---|---|---|
| Validation, first 100 clips | 70.12% | 59.93% | 43.30% | 27.11% |
| Formal Arabic (FLEURS), 200 clips | 14.75% | 18.45% | 4.09% | 6.08% |

Normalized text; lower is better.

- Fine-tuning helped on the dialect and **hurt on formal Arabic**.
- The validation clips were also used to pick the checkpoint, so this is
  not a final test.
"""
)

st.subheader("Widest fine-tuned result: 300 random validation clips")
c1, c2 = st.columns(2)
c1.metric("WER", "38.74%")
c2.metric("CER", "16.15%")
st.caption(
    "This is a different sample, so do not compare it directly with the "
    "100-clip row above."
)

# ---------------- Metric definitions ----------------
st.header("Metric definitions")
st.markdown(
    """
| Metric | Formula | Meaning |
|---|---|---|
| **WER** | (S + D + I) / N over words | Word Error Rate, lower is better |
| **CER** | (S + D + I) / N over characters | Character Error Rate, lower is better |

S = substitutions, D = deletions, I = insertions, N = reference length.
"""
)
