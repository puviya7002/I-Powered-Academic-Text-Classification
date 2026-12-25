
import csv
import json
import re
from collections import Counter, defaultdict

# 1. Read the dataset
with open("stress_dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    data = list(reader)

if not data:
    raise ValueError("The dataset is empty.")

# 2. Prepare text
def tokenize(text):
    return re.findall(r"\b[a-z]+\b", text.lower())

# 3. Count words and labels
class_counts = Counter()
word_counts = defaultdict(Counter)
total_words = Counter()
vocabulary = set()

for item in data:
    label = item["label"].strip()
    words = tokenize(item["text"])

    if not label or not words:
        continue

    class_counts[label] += 1
    word_counts[label].update(words)
    total_words[label] += len(words)
    vocabulary.update(words)

if len(class_counts) < 2:
    raise ValueError("The dataset must contain at least two labels.")

# 4. Build the model
model = {
    "class_counts": dict(class_counts),
    "word_counts": {
        label: dict(counts)
        for label, counts in word_counts.items()
    },
    "total_words": dict(total_words),
    "vocabulary": sorted(vocabulary),
    "total_samples": sum(class_counts.values())
}

# 5. Save the trained model
with open("stress_model.json", "w", encoding="utf-8") as file:
    json.dump(model, file, indent=4)

print("Model training completed!")
print("Total training samples:", model["total_samples"])
print("Vocabulary size:", len(vocabulary))
print("Classes:", list(class_counts.keys()))
print("Saved model as stress_model.json")
