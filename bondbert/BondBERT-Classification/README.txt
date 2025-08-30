============================================================
 BondBERT - Classification Model README
============================================================

This document provides details about the fine-tuned sentiment classification model.

--------------------
1. Model Description
--------------------
This is a fine-tuned version of the `yiyanghkust/finbert-pretrain` model, adapted for sentiment classification of financial news articles. The model is trained to categorise text into one of three classes: Negative, Neutral, or Positive.

The output of the model includes the predicted class, the probabilities for each of the three classes, and a continuous Net Diffusion Index (NDI) score from -1 to 1, calculated from the positive and negative probabilities.

--------------------
2. Training Details
--------------------
- Base Model: `yiyanghkust/finbert-pretrain`
- Task: 3-Class Sentiment Classification (Negative, Neutral, Positive)
- Training Data: A corpus of bond market news articles with publication dates from the start of 2018 up to and including 31st December 2021. Sentiment labels were provided by the `gpt-4.1-nano` model.
- Key Hyperparameters:
  - Learning Rate: 2.53e-05
  - Number of Epochs: 4

--------------------
3. Required Files
--------------------
To use this model for predictions, your folder must contain the following essential files. Other files, such as `optimizer.pt`, are only required for resuming training and can be deleted.

- config.json
- model.safetensors
- special_tokens_map.json
- tokenizer_config.json
- vocab.txt

--------------------
4. How to Use
--------------------
Prerequisites:
You need Python with the following libraries installed:
- torch
- transformers
- numpy

You can install them using pip:
pip install torch transformers numpy

Setup:
1. Place this README file inside the model folder (e.g., `BondBERT - Classification`).
2. Create a new Python script (e.g., `predict.py`) in the same directory.
3. Copy the code from the "Example Script" section below into your `predict.py` file.

Execution:
1. Modify the `example_articles` list in the script with the text you want to analyse.
2. Run the script from your terminal: python predict.py

--------------------
5. Example Script
--------------------
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

# --- 1. CONFIGURATION ---
# This should be the path to the folder containing this README.
MODEL_PATH = "./"

# Add the articles you want to test here
example_articles = [
    "Despite market volatility, corporate bond issuance remained strong, signalling investor confidence in the sector.",
    "A surprise drop in unemployment figures has led to a sharp sell-off in government bonds, with yields rising across the board."
]

# --- 2. FUNCTIONS TO LOAD AND USE THE MODEL ---

def load_finetuned_model(model_path):
    """Loads the fine-tuned model and tokenizer from a local folder."""
    print(f"--- Loading model from: {model_path} ---")
    if not os.path.isdir(model_path):
        print(f"ERROR: Model directory not found at '{model_path}'.")
        return None, None, None
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    print(f"Model loaded successfully onto {device}.")
    return model, tokenizer, device

def predict_sentiment(text, model, tokenizer, device, max_length=512):
    """Scores a single piece of text, handling long articles via chunking."""
    if not isinstance(text, str) or not text.strip(): return None
    
    chunk_size = max_length - 2
    inputs = tokenizer(text, return_tensors="pt", truncation=False, add_special_tokens=False)
    input_ids = inputs['input_ids'][0]
    chunks = [input_ids[i:i + chunk_size] for i in range(0, len(input_ids), chunk_size)]
    all_outputs = []
    
    with torch.no_grad():
        for chunk in chunks:
            token_batch = torch.cat([
                torch.tensor([tokenizer.cls_token_id]), chunk, torch.tensor([tokenizer.sep_token_id])
            ]).unsqueeze(0).to(device)
            attention_mask = torch.ones_like(token_batch).to(device)
            outputs = model(input_ids=token_batch, attention_mask=attention_mask)
            all_outputs.append(outputs.logits.cpu())
            
    avg_logits = torch.stack(all_outputs).mean(dim=0)
    
    probs = torch.nn.functional.softmax(avg_logits, dim=-1).squeeze()
    labels_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    predicted_class_id = torch.argmax(probs).item()
    
    p_pos = probs[2].item()
    p_neg = probs[0].item()
    denominator = p_pos + p_neg
    ndi_score = 0.0 if denominator == 0 else (p_pos - p_neg) / denominator
    
    return {
        "predicted_class": labels_map[predicted_class_id],
        "ndi_score": ndi_score,
        "probabilities": {
            "Negative": probs[0].item(),
            "Neutral": probs[1].item(),
            "Positive": probs[2].item()
        }
    }

# --- 3. RUN PREDICTIONS ---
if __name__ == "__main__":
    model, tokenizer, device = load_finetuned_model(MODEL_PATH)

    if model:
        print("\n--- Running Predictions ---")
        for i, article in enumerate(example_articles):
            print(f"\nArticle {i+1}: \"{article}\"")
            prediction = predict_sentiment(article, model, tokenizer, device)
            
            if prediction:
                print(f"  -> Predicted Class: {prediction['predicted_class']}")
                print(f"  -> NDI Score:       {prediction['ndi_score']:.4f}")
                print("     Probabilities:")
                for sentiment, prob in prediction['probabilities'].items():
                    print(f"       - {sentiment}: {prob:.4f}")