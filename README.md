# Hugging Face Text Summarizer

A classroom learning project that fine-tunes the **T5-small** sequence-to-sequence model for dialogue summarization using the **SAMSum** dataset.

The implementation follows the workflow taught in class: data loading and preprocessing, tokenization with the Hugging Face tokenizer, model fine-tuning with `Trainer`, saving/reloading the model, and generating a summary for a dialogue.

## Project details

- **Task:** Abstractive dialogue summarization
- **Pre-trained model:** `t5-small`
- **Dataset:** SAMSum
- **Main libraries:** Python, Pandas, PyTorch, Hugging Face Transformers
- **Training interface:** Hugging Face `Trainer`

## Repository structure

```text
huggingface-text-summarizer/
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

The notebook expects these CSV files in the `data/` directory:

- `samsum-train.csv`
- `samsum-validation.csv`
- `samsum-test.csv`

Each CSV contains the dialogue summarization fields used by the project: `id`, `dialogue`, and `summary`.

The dataset files are not included in this repository. Follow the instructions in [data/README.md](data/README.md) to place them locally.

## Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/chandusriii/huggingface-text-summarizer.git
   cd huggingface-text-summarizer
   ```

2. Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS / Linux**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Place the three SAMSum CSV files in the repository root, beside this README. The original classroom notebook reads the CSV files by filename from its working directory.

5. Open the notebook:

   ```bash
   jupyter notebook notebooks/text_summarizer.ipynb
   ```

Run the notebook cells in order. Training time depends on your hardware. The notebook saves the fine-tuned model and tokenizer to its configured output directory.

## Example use

The notebook demonstrates generating a summary from an input dialogue using the fine-tuned T5 model.

## Learning reference

This is a classroom learning project. The implementation was taught as part of coursework and is documented here as a learning exercise. The related reference project is:

- [Summarizer-HF by shradha-khapra](https://github.com/shradha-khapra/Summarizer-HF)

Please refer to the original repository for its own license and attribution terms.

## Notes

- Model weights and training outputs are generated locally and are not committed.
- The SAMSum dataset is kept outside Git to avoid adding large data files.
- This repository documents the classroom implementation; it does not claim independently developed model architecture or benchmark results.
