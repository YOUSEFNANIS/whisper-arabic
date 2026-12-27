
import io
from pathlib import Path

import soundfile as sf
import streamlit as st
import torch
from jiwer import wer, cer
from transformers import (
    WhisperProcessor,
    WhisperTokenizerFast,
    WhisperFeatureExtractor,
    AutoModelForSpeechSeq2Seq,
)


device = "cuda"
whisper_path = "whisper_weights/whisper-large-v3-turbo-sada22-decoder/checkpoint-3300"


@st.cache_resource(show_spinner="Loading Whisper…")
def load_whisper():
    tokenizer = WhisperTokenizerFast.from_pretrained(
        whisper_path, local_files_only=True
    )

    processor = WhisperProcessor(
        WhisperFeatureExtractor(feature_size=128), tokenizer
    )
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        whisper_path,
        local_files_only=True,
        dtype=torch.float16,
    ).to(device).eval()

    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = None
    return processor, model


def transcribe(audio_bytes):
    samples, _ = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    processor, model = load_whisper()
    inputs = processor(
        samples, sampling_rate=16_000, return_tensors="pt"
    )
    features = inputs.input_features.to(
        device=model.device, dtype=model.dtype
    )
    with torch.inference_mode():
        tokens = model.generate(
            features, language="arabic", task="transcribe"
        )
    return processor.batch_decode(
        tokens, skip_special_tokens=True
    )[0].strip()


st.set_page_config(
    page_title="Whisper Transcription", page_icon="🎙️"
)
st.title("🎙️ Whisper speech transcription")

reference_text = st.text_area(
    "Reference transcription (Ground Truth)",
    placeholder="Enter the correct Arabic transcription here...",
    height=150,
)


recording = st.audio_input("Record audio", sample_rate=16_000)
if recording is None or not st.button("Transcribe", type="primary"):
    st.stop()

try:
    with st.spinner("Transcribing…"):
        transcription = transcribe(recording.getvalue())

    if not transcription:
        st.warning(
            "No speech was detected. Try a clearer or longer recording."
        )
        st.stop()

    st.text_area(
        "Whisper transcription", value=transcription, height=160
    )

    if reference_text.strip():

        st.divider()
        st.header("📊 Model Evaluation")

        reference = reference_text.strip()

        whisper_wer = wer(reference, transcription) * 100
        whisper_cer = cer(reference, transcription) * 100

        col1, col2 = st.columns(2)
        col1.metric("Word Error Rate (WER)", f"{whisper_wer:.2f}%")
        col2.metric("Character Error Rate (CER)", f"{whisper_cer:.2f}%")

    else:
        st.info(
            "Enter a reference transcription to calculate WER and CER."
        )

except Exception as exc:
    st.error(f"Processing failed: {exc}")
