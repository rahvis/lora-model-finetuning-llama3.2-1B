import os
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

MODEL_ID = os.getenv("MODEL_ID", "vishwr/llama-3.2-1b-resume-assistant-v1")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    low_cpu_mem_usage=True,
)
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)

def infer(resume_text, instruction, max_new_tokens, temperature):
    prompt = f"{instruction}\n\nResume:\n{resume_text}\n"
    out = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        return_full_text=False,
    )
    return out[0]["generated_text"]

demo = gr.Interface(
    fn=infer,
    inputs=[
        gr.Textbox(lines=18, label="Resume Text"),
        gr.Textbox(value="Summarize this resume in 5 bullet points.", label="Instruction"),
        gr.Slider(64, 512, value=200, step=1, label="Max New Tokens"),
        gr.Slider(0.0, 1.0, value=0.2, step=0.1, label="Temperature"),
    ],
    outputs=gr.Textbox(lines=12, label="Model Output"),
    title="Resume Assistant",
    description="Public demo for the fine-tuned resume assistant model.",
)

if __name__ == "__main__":
    demo.launch()
