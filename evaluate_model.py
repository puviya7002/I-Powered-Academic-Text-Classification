
import csv
import json
import math
import re
from collections import Counter


# 1. Load the trained model
with open("stress_model.json", "r", encoding="utf-8") as file:
    model = json.load(file)


# 2. Text preprocessing
def tokenize(text):
    return re.findall(r"\b[a-z]+\b", text.lower())


# 3. Prediction function
def predict_text(text):
    words = tokenize(text)

    if not words:
        return None

    vocabulary = set(model["vocabulary"])
    total_samples = model["total_samples"]
    classes = model["class_counts"]

    scores = {}

    for label, class_count in classes.items():
        score = math.log(class_count / total_samples)

        total_words = model["total_words"][label]
        vocabulary_size = len(vocabulary)

        for word in words:
            if word not in vocabulary:
                continue

            word_count = model["word_counts"][label].get(word, 0)

            probability = (
                word_count + 1
            ) / (
                total_words + vocabulary_size
            )

            score += math.log(probability)

        scores[label] = score

    return max(scores, key=scores.get)


# 4. Load test dataset
with open("test_dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    test_data = list(reader)


# 5. Compare actual and predicted labels
actual_labels = []
predicted_labels = []

print("\nMODEL EVALUATION RESULTS")
print("-" * 35)

for item in test_data:
    actual = item["label"].strip()
    predicted = predict_text(item["text"])

    actual_labels.append(actual)
    predicted_labels.append(predicted)

    print("Text:", item["text"])
    print("Actual:", actual)
    print("Predicted:", predicted)
    print("-" * 35)


# 6. Calculate evaluation metrics
correct = sum(
    actual == predicted
    for actual, predicted in zip(actual_labels, predicted_labels)
)

total = len(actual_labels)

accuracy = correct / total if total else 0

labels = sorted(set(actual_labels) | set(predicted_labels))

print("\nEVALUATION METRICS")
print("-" * 35)

print(f"Accuracy: {accuracy * 100:.2f}%")

for label in labels:
    true_positive = sum(
        actual == label and predicted == label
        for actual, predicted in zip(actual_labels, predicted_labels)
    )

    false_positive = sum(
        actual != label and predicted == label
        for actual, predicted in zip(actual_labels, predicted_labels)
    )

    false_negative = sum(
        actual == label and predicted != label
        for actual, predicted in zip(actual_labels, predicted_labels)
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\nClass: {label}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1-score: {f1_score * 100:.2f}%")

# 7. Confusion Matrix

print("\nCONFUSION MATRIX")
print("-" * 35)

labels = ["Stress", "Not Stress"]

print(f"{'Actual / Predicted':<20}", end="")

for label in labels:
    print(f"{label:<12}", end="")

print()

for actual_label in labels:
    print(f"{actual_label:<20}", end="")

    for predicted_label in labels:
        count = sum(
            actual == actual_label and predicted == predicted_label
            for actual, predicted in zip(actual_labels, predicted_labels)
        )

        print(f"{count:<12}", end="")

    print()
