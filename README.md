# Hugging Face Text Summarizer

An abstractive text summarization project built with **T5-small**, **PyTorch**, and **Hugging Face Transformers**. The project explores how a pretrained sequence-to-sequence Transformer can be fine-tuned to turn conversational text into concise summaries, with a lightweight web interface for trying the model.

## Highlights

- Fine-tuning a pretrained T5-small model for dialogue summarization.
- Text cleaning, tokenization, and sequence-to-sequence model training.
- Generating summaries with beam search.
- Serving the locally saved model through a FastAPI backend.
- A responsive HTML interface for entering dialogue and viewing generated summaries.

## Tech stack

Python · PyTorch · Hugging Face Transformers · T5 · FastAPI · HTML · CSS · JavaScript

## Project visuals

![Text summarizer project banner](assets/project-banner.svg)

![Summarization workflow](assets/workflow.svg)

## Workflow

1. Prepare and preprocess the SAMSum dialogue dataset.
2. Tokenize dialogue inputs and target summaries with the T5 tokenizer.
3. Fine-tune T5-small using the Hugging Face Trainer.
4. Save the trained model and tokenizer locally.
5. Load the saved model in the FastAPI application.
6. Submit dialogue through the web interface and display the generated summary.

## Repository structure

```text
huggingface-text-summarizer/
├── app.py
├── index.html
├── assets/
│   ├── project-banner.svg
│   └── workflow.svg
├── notebooks/
│   └── text_summarizer.ipynb
├── data/
│   └── README.md
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Dataset

This project uses the **SAMSum** dialogue summarization dataset. The notebook expects these CSV files in the repository root:

- `samsum-train.csv`
- `samsum-validation.csv`
- `samsum-test.csv`

Each file contains `id`, `dialogue`, and `summary` columns. Dataset files are not committed to this repository; see [data/README.md](data/README.md) for setup guidance and obtain the data from its authorised distribution.

## Run locally

### 1. Clone and install

```bash
git clone https://github.com/chandusriii/huggingface-text-summarizer.git
cd huggingface-text-summarizer
python -m venv .venv
```

Activate the environment:

**Windows**
```powershell
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Train or place the fine-tuned model

Run the notebook at `notebooks/text_summarizer.ipynb` after placing the three SAMSum CSV files in the repository root. The notebook is configured to save the model and tokenizer in:

```text
saved_summary_model/
```

The web app expects this folder beside `app.py`. It is generated locally and should not be committed to Git.

### 3. Start the web application

```bash
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

The first summarization request loads the model into memory. The app uses CUDA when available and otherwise runs on CPU. The first load can take a little time.

## API

- `GET /` — serves the web interface.
- `GET /api/health` — reports application and local model availability.
- `POST /api/summarize` — accepts JSON in the form `{"text": "..." }` and returns `{"summary": "..." }`.

Interactive API documentation is available at `/docs` while the server is running.

## Notes

- The web interface requires a locally fine-tuned model in `saved_summary_model/`; it does not download model weights automatically.
- Training outputs, model checkpoints, virtual environments, and dataset files should remain outside Git.
- Generated summaries should be reviewed before being used in important contexts.
