# experiment.py - using two Groq models (active models)
import os
import re
from dotenv import load_dotenv
from datasets import load_dataset
from openai import OpenAI

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env file")

groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

print("Loading dataset...")
dataset = load_dataset("openai/gsm8k", "main", split="test")
SAMPLE_SIZE = 50
sample = dataset.shuffle(seed=42).select(range(SAMPLE_SIZE))
print(f"Loaded {len(sample)} problems.")

def extract_ground_truth(example):
    match = re.search(r"####\s*(-?\d+)", example["answer"])
    return match.group(1) if match else None

def base_prompt(question):
    return f"Question: {question}\n\nAnswer:"

def cot_prompt(question):
    return f"Question: {question}\n\nLet's think step by step."

def extract_answer_from_output(text):
    match = re.search(r"####\s*(-?\d+)", text)
    if match:
        return match.group(1)
    numbers = re.findall(r"-?\d+", text)
    return numbers[-1] if numbers else None

def call_groq(prompt, model_name):
    response = groq_client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300
    )
    return response.choices[0].message.content

# Use active models
# Define two active models. Replace these with IDs from the list you fetched.
MODEL_A = "llama-3.3-70b-versatile"
MODEL_B = "llama-3.1-8b-instant"

results = []
print("\nStarting experiment...\n")

for idx, item in enumerate(sample):
    question = item["question"]
    ground_truth = extract_ground_truth(item)
    if ground_truth is None:
        continue

    print(f"Processing {idx+1}/{len(sample)}...")

    out_a_base = call_groq(base_prompt(question), MODEL_A)
    ans_a_base = extract_answer_from_output(out_a_base)

    out_a_cot = call_groq(cot_prompt(question), MODEL_A)
    ans_a_cot = extract_answer_from_output(out_a_cot)

    out_b_base = call_groq(base_prompt(question), MODEL_B)
    ans_b_base = extract_answer_from_output(out_b_base)

    out_b_cot = call_groq(cot_prompt(question), MODEL_B)
    ans_b_cot = extract_answer_from_output(out_b_cot)

    results.append({
        "question": question,
        "ground_truth": ground_truth,
        "modelA_base": ans_a_base,
        "modelA_cot": ans_a_cot,
        "modelB_base": ans_b_base,
        "modelB_cot": ans_b_cot,
    })

def accuracy(results, key):
    correct = sum(1 for r in results if r[key] == r["ground_truth"])
    return correct / len(results) * 100

acc_a_base = accuracy(results, "modelA_base")
acc_a_cot = accuracy(results, "modelA_cot")
acc_b_base = accuracy(results, "modelB_base")
acc_b_cot = accuracy(results, "modelB_cot")

print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(f"{MODEL_A} - Base prompt:    {acc_a_base:.2f}%")
print(f"{MODEL_A} - CoT prompt:     {acc_a_cot:.2f}%")
print(f"{MODEL_B} - Base prompt:    {acc_b_base:.2f}%")
print(f"{MODEL_B} - CoT prompt:     {acc_b_cot:.2f}%")
print("="*50)

import pandas as pd
df = pd.DataFrame(results)
df.to_csv("experiment_results.csv", index=False)
print("\nResults saved to experiment_results.csv")