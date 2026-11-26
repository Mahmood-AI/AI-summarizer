import os
import torch
import gradio as gr
from transformers import pipeline
from transformers.utils import logging as hf_logging
import warnings
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")

# Initialize Gemini LLM using the current active model
llm_model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.1
)

# Prompt template for summarizing meeting key points
temp = """List the key points with details from the following context:
{context}"""

pt = PromptTemplate(
    input_variables=["context"],
    template=temp
)

prompt_to_llm = pt | llm_model

def transcript_audio(audio_file):
    # Local Whisper transcription pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )
    
    transcript_txt = pipe(audio_file, batch_size=8)["text"]
    
    # Send text to Gemini through LangChain
    response = prompt_to_llm.invoke({"context": transcript_txt})
    
    # Extract clean text string from the response
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, list):
            return "".join([item.get("text", "") for item in content if isinstance(item, dict)])
        return str(content)
    
    return str(response)

# Gradio Web Interface
audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox(label="Meeting Summary & Key Points")

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Local AI Meeting Assistant",
    description="Upload an audio recording to transcribe locally via Whisper and summarize via Google Gemini."
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)