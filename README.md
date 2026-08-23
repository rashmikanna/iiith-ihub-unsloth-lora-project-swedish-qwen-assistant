# iiith-ihub-unsloth-lora-project
# Building a Natural Swedish AI Assistant with Qwen2.5 & LoRA
---

**Project Overview:** This project bridges the gap between rigid machine translation and natural human conversation. By fine-tuning Qwen2.5 using LoRA via the **Unsloth** framework, the resulting assistant handles Swedish instructions with native fluency, cultural context, and natural phrasing rather than literal translations—all trained efficiently on a single GPU.

### Summary
* **Author:** Rashmi Kanna
* **Base Model:** `unsloth/Qwen2.5-7B-bnb-4bit`
* **Adaptation Technique:** Low-Rank Adaptation (LoRA / QLoRA)
* **Dataset:** `nicher92/magpie_llama70b_200k_filtered_swedish`
* **Framework:** Unsloth (2x Faster 4-bit QLoRA)
* **Trainable Parameters:** 40,370,176 out of 7,655,986,688 (**0.53%** of total weights)

---
# Documentation

## 1. Training Benchmarks & Hardware Footprint
Fine-tuning was executed using the **Unsloth** optimization framework on a single NVIDIA Tesla T4 GPU (14.56 GB VRAM).

| Metric | Value |
| :--- | :--- |
| **Training Duration** | 12.58 minutes (755 seconds) |
| **Total Steps** | 60 steps |
| **Initial Loss (Step 1)** | 1.0118 |
| **Final Loss (Step 60)** | 0.7823 |
| **Peak VRAM (LoRA Overhead)** | 2.13 GB |
| **Total Peak VRAM Reserved** | 7.52 GB (51.6% of GPU capacity) |
| **Optimizer** | AdamW 8-bit |
| **Learning Rate** | $2 \times 10^{-4}$ (Linear schedule with 5 warmup steps) |

---

## 2. Model Features & Capabilities
1. **Native Conversational Fluency:** Capable of handling instructions, creative writing, and reasoning tasks in Swedish without defaulting to word-for-word English translation logic.
2. **Modular Architecture:** Saved as lightweight LoRA adapters (`lora_model`), allowing the model to be merged, exported to GGUF, or loaded dynamically over base weights.
3. **Streaming Inference:** Integrated interactive chat interface utilizing Hugging Face `TextStreamer` for real-time token generation.

---

## 3. Intended Use
* **Primary Use:** General Swedish language instruction following, Q&A, and conversational assistance.
* **Limitations:** As a 60-step adapter prototype, the model may occasionally hallucinate facts or output minor grammar inconsistencies when exposed to domain-specific jargon outside the scope of the training dataset.


> ### **Quick Testing Note**  
> You can test this model interactively in **Cell 9 (Model Testing)**.
> * **How to run:** Execute Cell 9, type your Swedish instruction into the prompt box, and press `Enter`. The model will stream its response in real-time.
> * **To exit:** Type `exit` or `quit` in the prompt box to end the interactive session.
