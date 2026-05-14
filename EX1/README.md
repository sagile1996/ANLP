# NLP Exercise 1 — BERT Fine-Tuning on MRPC

## Overview

This project fine-tunes a pretrained BERT model (`bert-base-uncased`) on the MRPC dataset from GLUE for paraphrase detection.
The MRPC dataset is part of the GLUE benchmark and contains pairs of sentences labeled as paraphrase or non-paraphrase.

The task is binary classification:
- `1` → the two sentences are paraphrases
- `0` → the two sentences are not paraphrases

---

## Files

- `ex1.py` - main training and prediction script
- `res.txt` - validation accuracies for different hyperparameter configurations
- `predictions.txt` - predictions on the MRPC test set
- `requirements.txt` - required Python packages
- `train_loss.png` - training loss visualization

---

## Training

Example command:

```bash
python ex1.py \
  --do_train \
  --max_train_samples -1 \
  --max_eval_samples -1 \
  --num_train_epochs 3 \
  --lr 3e-5 \
  --batch_size 16
```

---

## Prediction

Example command:

```bash
python ex1.py \
  --do_predict \
  --max_predict_samples -1 \
  --model_path models/epoch_num_3_lr_3e-05_batch_size_16
```

---

## Best Result

Best validation accuracy achieved:

```text
0.8676
```

Using:
- epochs = 3
- learning rate = 3e-5
- batch size = 16

---

## Qualitative Analysis
The weaker model (trained for only one epoch) tended to over-predict the paraphrase label when sentence pairs had high lexical overlap.

Many errors occurred when the two sentences shared entities, phrases, or topics but differed in semantic meaning or factual details.

The stronger model was better at distinguishing between superficial lexical similarity and true semantic equivalence.