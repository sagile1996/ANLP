
import argparse
import os
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)

import evaluate


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_train_samples", type=int, default=-1)
    parser.add_argument("--max_eval_samples", type=int, default=-1)
    parser.add_argument("--max_predict_samples", type=int, default=-1)

    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)

    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_predict", action="store_true")
    parser.add_argument("--model_path", type=str, default=None)
    

    return parser.parse_args()


def limit_samples(dataset, max_samples):
    if max_samples != -1:
        return dataset.select(range(max_samples))
    return dataset


def main():
    args = parse_args()

    print("Loading dataset...")
    dataset = load_dataset("nyu-mll/glue", "mrpc")

    train_dataset = limit_samples(dataset["train"], args.max_train_samples)
    eval_dataset = limit_samples(dataset["validation"], args.max_eval_samples)
    predict_dataset = limit_samples(dataset["test"], args.max_predict_samples)

    print("Train size:", len(train_dataset))
    print("Eval size:", len(eval_dataset))

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    def preprocess_function(examples):
        return tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            truncation=True
        )

    print("Tokenizing...")
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_eval = eval_dataset.map(preprocess_function, batched=True)
    tokenized_predict = predict_dataset.map(preprocess_function, batched=True)
    # Data collator (dynamic padding)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Load model
    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2
    )

    # Metric
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy.compute(predictions=preds, references=labels)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="models",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.num_train_epochs,

        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=1,

        report_to="wandb",
        run_name=f"lr_{args.lr}_bs_{args.batch_size}_ep_{args.num_train_epochs}"
    )

    # Trainer
    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)
    if args.do_train:
        print("Starting training...")
        trainer.train()

        print("Evaluating...")
        results = trainer.evaluate()

        eval_acc = results["eval_accuracy"]

        print("Validation accuracy:", eval_acc)

        with open("res.txt", "a") as f:
            f.write(
                f"epoch_num: {args.num_train_epochs}, "
                f"lr: {args.lr}, "
                f"batch_size: {args.batch_size}, "
                f"eval_acc: {eval_acc:.4f}\n"
        )
        model_dir = (
          f"models/"
          f"epoch_num_{args.num_train_epochs}_"
          f"lr_{args.lr}_"
          f"batch_size_{args.batch_size}"
      )

        trainer.save_model(model_dir)
        tokenizer.save_pretrained(model_dir)

        print(f"Model saved to {model_dir}")
    if args.do_predict:
        if args.model_path is None:
            raise ValueError("You must provide --model_path when using --do_predict")

        print("Loading model for prediction...")
        model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
        model.eval()

        prediction_trainer = Trainer(
          model=model,
          data_collator=data_collator
        )

        print("Predicting...")
        predictions_output = prediction_trainer.predict(tokenized_predict)
        predictions = np.argmax(predictions_output.predictions, axis=-1)

        with open("predictions.txt", "w", encoding="utf-8") as f:
             for example, pred in zip(predict_dataset, predictions):
                sentence1 = example["sentence1"]
                sentence2 = example["sentence2"]
                f.write(f"{sentence1}###{sentence2}###{int(pred)}\n")

        print("Predictions written to predictions.txt")  
if __name__ == "__main__":
    main()
