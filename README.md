# Dialogue Text Summarizer

An abstractive dialogue summarization application built by fine-tuning **T5-small** on the **SAMSum** dataset. It converts multi-speaker conversations into short, readable summaries and serves the locally saved model through a **FastAPI** backend with a simple HTML/CSS/JavaScript interface.

The project covers the end-to-end workflow: dataset preparation, text preprocessing, tokenization, Transformer fine-tuning, local model saving, API integration, and browser-based inference.

## Features

- Fine-tuned T5-small sequence-to-sequence Transformer for conversational summarization.
- Preprocessing of dialogue and reference summaries.
- Hugging Face tokenizer and Trainer-based model training.
- Local inference using the saved model and tokenizer.
- FastAPI endpoints for health checks and summary generation.
- Browser interface to submit a conversation and view its generated summary.
- CPU inference support, with CUDA used when available.

## Tech stack

**Python · PyTorch · Hugging Face Transformers · T5-small · SAMSum · FastAPI · HTML · CSS · JavaScript**

## Project workflow

1. Load the SAMSum dialogue dataset.
2. Select training and validation samples for the Colab training run.
3. Clean the dialogue and target summary text.
4. Tokenize dialogue inputs and summary labels using the T5 tokenizer.
5. Fine-tune the pretrained T5-small model.
6. Save the fine-tuned model and tokenizer locally.
7. Load the saved model in the FastAPI application.
8. Send conversation text from the web interface to the API and display the generated summary.

![Summarization workflow](assets/workflow.svg)

## Model training

The model was fine-tuned from the pretrained `t5-small` checkpoint using the SAMSum dataset.

| Setting | Value |
| --- | --- |
| Base model | `t5-small` |
| Dataset | SAMSum |
| Training examples used | 4,000 |
| Validation examples used | 500 |
| Epochs | 6 |
| Batch size | 8 |
| Maximum input length | 512 tokens |
| Maximum target length | 150 tokens |
| Training framework | Hugging Face Transformers Trainer |
| Runtime environment | Google Colab |

### Recorded training output

- Global steps: **3,000**
- Training loss: **1.6704**
- Training runtime: **701.59 seconds** (about 11.7 minutes)

These are the recorded results from this training run, not a claim of benchmark-level performance.

## What the model does well

T5-small is a compact encoder-decoder Transformer. In this project, it can produce concise, readable summaries that capture the main topic and central information in many short conversations.

## Current limitations

Qualitative checks with custom conversations showed that the model can sometimes:

- Leave out secondary details such as amounts, dates, or action items.
- Miss an important change or cancellation later in a conversation.
- Preserve an earlier statement even when a later message corrects it.
- Lose details when the input is long or contains several related events.

For example, in a conversation where travel plans were cancelled because of bad weather, one generated summary still described the participants as going to the beach. This illustrates why generated summaries should be checked for factual accuracy, especially around negation, corrections, and changed plans.

These checks were manual examples, not a formal evaluation benchmark. No ROUGE or BERTScore result is reported here.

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

The fine-tuned model directory, `saved_summary_model/`, is created locally after training and is intentionally not committed to this repository.

## Dataset

This project uses the **SAMSum** dataset, which contains chat-style dialogues paired with human-written summaries.

The notebook expects these CSV files in the repository root:

- `samsum-train.csv`
- `samsum-validation.csv`
- `samsum-test.csv`

Each CSV is expected to contain `id`, `dialogue`, and `summary` columns. Dataset files are not included in this repository. See [data/README.md](data/README.md) for setup guidance and obtain the dataset from its authorised distribution.

For the documented Colab training run, 4,000 training rows and 500 validation rows were sampled from the available training and validation data using `random_state=42`.

## Run the notebook in Google Colab

You can reproduce the training workflow yourself in Google Colab. You do not need to clone the repository onto your computer first.

1. Open [the training notebook](notebooks/text_summarizer.ipynb) in GitHub.
2. Select **Open in Colab** (or download the notebook and upload it to [Google Colab](https://colab.research.google.com/)).
3. In Colab, select **Runtime → Change runtime type** and choose a GPU if one is available. CPU also works but training will take longer.
4. Run the setup cell and upload the three SAMSum CSV files when prompted: `samsum-train.csv`, `samsum-validation.csv`, and `samsum-test.csv`. The notebook trains using the train and validation files; the test file is included for future evaluation.
5. Run the remaining cells from top to bottom. The notebook samples 4,000 training rows and 500 validation rows (with `random_state=42`), preprocesses and tokenizes them, fine-tunes T5-small, and saves the model and tokenizer in `saved_summary_model/`.
6. Download the `saved_summary_model` folder from the Colab Files panel if you want to run the FastAPI application locally. Place it beside `app.py`.

**Note:** The dataset CSVs and trained model checkpoint are not stored in this repository. Each person running the notebook must provide the dataset files and train their own model (or use their own saved checkpoint). Training time depends on the Colab hardware and availability.

## Generate your own summary

After training, run the final interactive cell in the notebook. Enter or paste any conversation when prompted; the fine-tuned model will generate and print a summary. You can repeat this with different conversations. You can also use the web application locally: paste a conversation into the text box and click **Generate Summary**.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/chandusriii/huggingface-text-summarizer.git
cd huggingface-text-summarizer
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the fine-tuned model

Run `notebooks/text_summarizer.ipynb` in Google Colab or locally after providing the required SAMSum CSV files. The notebook saves the trained model and tokenizer to:

```text
saved_summary_model/
```

Place that folder beside `app.py`. The web application expects the local fine-tuned model; it does not automatically download the trained weights.

### 5. Start the application

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

The model is loaded when the application handles its first summarization request. CPU is supported; CUDA is used when available. The initial model load may take a little time.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Serves the web interface |
| GET | `/api/health` | Reports application and local model availability |
| POST | `/api/summarize` | Accepts dialogue text and returns a generated summary |

Example request:

```json
{
  "text": "Alex: Are we meeting at 5?\nSam: Can we make it 6 instead?\nAlex: Sure, see you at 6."
}
```

Example response shape:

```json
{
  "summary": "Alex and Sam agree to meet at 6."
}
```

Interactive API documentation is available at **http://127.0.0.1:8000/docs** while the server is running.

## Future improvements

- Evaluate on the held-out SAMSum test split using ROUGE and/or BERTScore.
- Expand training beyond the sampled subset and compare results.
- Improve handling of negation, corrections, cancellations, and chronological changes.
- Add automated tests for API responses and summarization edge cases.

## Notes

- This is an educational and portfolio project demonstrating a fine-tuned text-generation model integrated into a working web application.
- T5-small was selected as a lightweight model; it may omit details and should not be treated as a perfect fact extractor.
- Review generated summaries before relying on them for important decisions.
- Keep datasets, model checkpoints, virtual environments, and other large training artifacts out of Git.
