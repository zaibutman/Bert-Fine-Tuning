<div align="center">

# 🎭 BERT Fine-Tuning for Sentiment Analysis

### Fine-tuning pretrained BERT on the IMDb dataset for binary sentiment classification

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-BERT-FFD21E?style=for-the-badge)](https://huggingface.co/transformers/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Overview

This project fine-tunes **`bert-base-uncased`** on the **IMDb movie reviews** dataset to classify reviews as positive or negative, using Hugging Face's `transformers` and `datasets` libraries with the high-level `Trainer` API. It demonstrates transfer learning: starting from a pretrained language model and adapting it to a downstream sentiment classification task with a small number of epochs.

## 📊 Dataset

- **Source:** [IMDb Large Movie Review Dataset](https://huggingface.co/datasets/imdb) (Hugging Face `datasets`)
- **Train set:** 25,000 labeled reviews
- **Test set:** 25,000 labeled reviews
- **Unsupervised set:** 50,000 additional unlabeled reviews (not used in this notebook)
- **Labels:** binary — positive / negative
- **Tokenization:** `bert-base-uncased` tokenizer, max sequence length 256, padded/truncated

## 🧠 Approach

1. **Data loading** — IMDb dataset loaded directly via Hugging Face `datasets.load_dataset("imdb")`.
2. **Tokenization** — reviews tokenized with the BERT tokenizer (`padding="max_length"`, `truncation=True`, `max_length=256`), formatted as PyTorch tensors.
3. **Model** — `AutoModelForSequenceClassification` loads pretrained `bert-base-uncased` weights with a fresh classification head (2 labels) on top.
4. **Fine-tuning** — trained with the Hugging Face `Trainer` for 2 epochs (`lr=2e-5`, batch size 8, weight decay 0.01), evaluating once per epoch.
5. **Inference** — a helper snippet tokenizes custom text and returns a Positive/Negative prediction from the fine-tuned model.

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-FFD21E?style=flat-square)
![Datasets](https://img.shields.io/badge/🤗_Datasets-FFD21E?style=flat-square)
![BERT](https://img.shields.io/badge/BERT-base--uncased-4285F4?style=flat-square)

## 📈 Results

| Metric | Value |
|---|---|
| **Epochs** | 2 |
| **Final training loss** | 0.430 |
| **Evaluation loss** | 0.595 |
| **Training time** | ~34 min (24.6 samples/sec) |

**Sample inference:** `"This movie was absolutely amazing."` → predicted **Positive** ✅

> ⚠️ **Note:** The `Trainer` in this notebook was run without a `compute_metrics` function, so `trainer.evaluate()` only reports **eval_loss**, not accuracy/F1/precision/recall. The loss values suggest reasonable convergence (train loss dropping below eval loss, no signs of divergence), but a proper accuracy figure isn't available yet — see Future Improvements.

## 📁 Project Structure

```
bert-fine-tuning-imdb/
├── bert-fine-tuning.ipynb   # Main notebook (fine-tuning + inference)
├── results/                 # Trainer checkpoints (generated on run)
├── README.md                # Project documentation
└── LICENSE
```

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/zaibutman/bert-fine-tuning-imdb.git
cd bert-fine-tuning-imdb

# Install dependencies
pip install torch transformers datasets jupyter

# Launch the notebook (IMDb dataset downloads automatically)
jupyter notebook bert-fine-tuning.ipynb
```

**Run inference on your own text:**

```python
text = "This movie was absolutely amazing."
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)

prediction = torch.argmax(outputs.logits, dim=1).item()
print("Positive" if prediction == 1 else "Negative")
```

## 🔮 Future Improvements

- Add a `compute_metrics` function (accuracy, precision, recall, F1) to `Trainer` for a proper quantitative evaluation, not just loss
- Train for more epochs with a validation split held out from training data to monitor overfitting
- Try `DistilBERT` for faster training/inference with minimal accuracy trade-off
- Add a confusion matrix and misclassified-example inspection to understand failure modes
- Experiment with learning rate scheduling and gradient accumulation for larger effective batch sizes
- Deploy the fine-tuned model behind a simple API (FastAPI/Flask) or Streamlit demo

## 🏷️ Tags

`nlp` `bert` `transfer-learning` `sentiment-analysis` `huggingface-transformers` `text-classification` `deep-learning`

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
