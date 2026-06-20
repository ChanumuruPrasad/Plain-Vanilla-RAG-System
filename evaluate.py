import pandas as pd
import numpy as np
import os
from config import *

def map_context_to_doc(context_str):
    """
    Maps the boilerplate text in contexts column to the expected PDF document name.
    """
    c = str(context_str).lower()
    if "dpm 2025 volume i" in c:
        return "DPM-2025-VOLUME-I.pdf"
    elif "dpm 2025 volume ii" in c:
        return "DPM-2025-VOLUME-II.pdf"
    elif "dfpds booklet 2024" in c:
        return "Delegation_of_Financial_Powers_Rules_2024_Booklet.pdf"
    elif "navy regulations part i" in c or "regsnavyi" in c:
        return "RegsNavyI.pdf"
    elif "navy regulations part ii" in c or "regsnavyii" in c:
        return "RegsNavyII.pdf"
    elif "navy regulations part iii" in c or "regsnavyiii" in c:
        return "RegsNavyIII.pdf"
    elif "navy regulations part iv" in c or "regsnavyiv" in c:
        return "RegsNavyIV.pdf"
    return "Unknown"

def main():
    if not os.path.exists(OUTPUT_FILE):
        print(f"Error: {OUTPUT_FILE} not found. Please run answer.py first to generate predictions.")
        return

    print("Loading test and submission files...")
    test_df = pd.read_csv(TEST_FILE)
    sub_df = pd.read_csv(OUTPUT_FILE)

    merged = pd.merge(test_df, sub_df, on="id")
    merged["expected_doc"] = merged["contexts"].apply(map_context_to_doc)

    print("\n--- Evaluation Results ---")
    
    # 1. Source Retrieval Accuracy
    valid_expected = merged[merged["expected_doc"] != "Unknown"]
    if len(valid_expected) > 0:
        correct_source = (valid_expected["pred_source"] == valid_expected["expected_doc"]).sum()
        source_acc = correct_source / len(valid_expected) * 100
        print(f"Document Retrieval Accuracy: {source_acc:.2f}% ({correct_source}/{len(valid_expected)})")
    else:
        print("Could not determine expected documents from test context column.")

    # 2. Answered vs Refused stats
    total_q = len(merged)
    refused = (merged["prediction"] == "Insufficient information in corpus.").sum()
    answered = total_q - refused
    print(f"Total Questions: {total_q}")
    print(f"Answered: {answered} ({answered/total_q*100:.2f}%)")
    print(f"Refused (Insufficient Information): {refused} ({refused/total_q*100:.2f}%)")

    # 3. Print a few samples
    print("\nSample Predictions:")
    sample_size = min(3, len(merged))
    samples = merged.sample(sample_size, random_state=42)
    for _, row in samples.iterrows():
        print(f"\nID: {row['id']}")
        print(f"Question: {row['question']}")
        print(f"Expected Doc: {row['expected_doc']}")
        print(f"Predicted Doc: {row['pred_source']}")
        print(f"Predicted Section: {row['pred_section']}")
        print(f"Prediction: {row['prediction'][:150]}...")
        print("-" * 50)

if __name__ == "__main__":
    main()
