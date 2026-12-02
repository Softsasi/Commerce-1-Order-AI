# Commerce-1-Order-AI (8B) — Trilingual Autonomous Ordering & Tool Calling

Built by **[Softsasi](https://www.softsasi.com)** — *Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company*.

- **Live Production App:** [Softsasi E-Commerce](https://www.softsasi.com/services/ecommerce)
- **Ollama:** [`ollama run Softsasi/commerce-1-order`](https://ollama.com/Softsasi/commerce-1-order)
- **Hugging Face:** [Model](https://huggingface.co/Softsasi/Commerce-1-Order-AI) · [GGUF](https://huggingface.co/Softsasi/Commerce-1-Order-AI-GGUF) · [Dataset](https://huggingface.co/datasets/Softsasi/Commerce-1-Order-AI-Dataset) · [Demo Space](https://huggingface.co/spaces/Softsasi/Commerce-1-Order-AI-Demo)
- **Kaggle:** [Model](https://www.kaggle.com/models/shakilanowersamrat/commerce-1-order-ai) · [Dataset](https://www.kaggle.com/datasets/shakilanowersamrat/commerce-1-order-ai-dataset-trilingual-ordering) · [Notebook](https://www.kaggle.com/code/shakilanowersamrat/commerce-1-order-ai-8b-trilingual-quickstart)
- **License:** Apache 2.0

---

## Why We Built `Commerce-1-Order-AI`

Customers on Bangladeshi e-commerce stores and delivery platforms switch mid-sentence between **English, Bangla, and Romanized Banglish** while adding items, modifying quantities, applying coupons, and checking out.

## Role in Softsasi Software

Autonomous shopping & ordering agent for **[Softsasi E-Commerce](https://www.softsasi.com/services/ecommerce)**, emitting structured `<tool_call>` JSON for cart, delivery, and order APIs.

## Why `unsloth/Qwen3-8B-unsloth-bnb-4bit` (8B params) Is Optimal Here

`Qwen3-8B` (`5.0 GB` `Q4_K_M`, `40K` context) provides the multi-turn reasoning depth required for reliable multi-step `<tool_call>` state management across `101+` SKUs and noisy Banglish phrasing.

## Training & Evaluation Metrics

- **Dataset:** `1,900` trilingual tool-calling conversations (`1,600` train / `80` eval in run, `3,386` validated `<tool_call>` JSONs)
- **Training Loss:** `1.9767` (Step 1) → **`0.0538` (Step 33)**
- **Validation Loss:** `0.42558` (Step 15) → **`0.1258` (Step 30)**

---

## Quickstart

### 1. Run Locally with Ollama

```bash
ollama run Softsasi/commerce-1-order
```

### 2. Python Inference (`inference.py`)

```bash
pip install -r requirements.txt
python inference.py
```

### 3. Production FastAPI Server (`server.py`) & Docker

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or with Docker:
docker build -t softsasi-commerce-1-order-ai .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 softsasi-commerce-1-order-ai
```

### 4. Evaluation (`evaluate.py`)

```bash
python evaluate.py
```

---

## Connect with Softsasi

**Softsasi** — Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company.

| Platform | Link |
| :--- | :--- |
| **Website** | [softsasi.com](https://www.softsasi.com) |
| **Sitemap** | [softsasi.com/sitemap](https://www.softsasi.com/sitemap) |
| **GitHub Suite** | [github.com/Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite) |
| **Hugging Face** | [huggingface.co/Softsasi](https://huggingface.co/Softsasi) ([Suite Collection](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)) |
| **Kaggle** | [kaggle.com/shakilanowersamrat](https://www.kaggle.com/shakilanowersamrat) ([Suite Collection](https://www.kaggle.com/work/collections/19710065)) |
| **Ollama** | [ollama.com/Softsasi](https://ollama.com/Softsasi) |
| **LinkedIn** | [linkedin.com/company/softsasi](https://linkedin.com/company/softsasi) |
| **YouTube** | [youtube.com/@softsasillc](https://www.youtube.com/@softsasillc) |
| **X (Twitter)** | [x.com/Softsasillc](https://x.com/Softsasillc) |
| **Facebook** | [facebook.com/softsasi](https://www.facebook.com/softsasi) |

---

## Verified Proof (`Base Model` vs. `Softsasi Fine-Tune`)

Evaluated deterministically (`temperature=0.0`, `think=False`) via **[Softsasi Evals](https://github.com/Softsasi/-Softsasi-AI-Suite/tree/main/evals)** ([`softsasi-evals`](https://github.com/Softsasi/softsasi-evals)):

| Task & Compute | Model | Cases | Valid JSON Schema % | Task Accuracy % | Speed & Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Store Search (CPU, EN/BN/Banglish)** | Stock `qwen3.5:0.8b` (Base) | `50` | `0.0%` (`0/50`) | `0.0%` (`0/50`) | `1.2 tok/s` · `79.73 s` · `520.2 MB` RAM |
| **Store Search (CPU, EN/BN/Banglish)** | **`Softsasi/store-1-search`** | `50` | **`100.0%` (`50/50`)** | **`86.0%` (`43/50`)** | **`4.4 tok/s` (`3.7×`) · `15.54 s` (`5.1×`) · `626.8 MB` RAM** |
| **Kanban Export v1 (`2× T4`)** | Stock `Qwen3-14B` (Base) | Unseen Probe | Failed hex/enums | Failed (`1,2,3` IDs) | Non-thinking 16-bit / QLoRA |
| **Kanban Export v1 (`2× T4`)** | **`Softsasi/Kanban-1-Planner`** | Unseen Probe | **`100.0%` Pass** | **`100.0%` Pass** | **`9.0 GB` `Q4_K_M` GGUF** |

- **Technical Report (4-Page PDF):** [`Softsasi_Enterprise_AI_Suite_Technical_Report.pdf`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/paper/Softsasi_Enterprise_AI_Suite_Technical_Report.pdf)
- **Full 430-Case Benchmark Runner (`SQLite` Text-to-SQL, `FEVER`, `<tool_call>`, `JSON`):** [`eval_runner.py`](https://github.com/Softsasi/-Softsasi-AI-Suite/blob/main/evals/eval_runner.py)
