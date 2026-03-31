import csv
import re
from collections import defaultdict
from math import log
documents = []
with open("MLLab\exp-05-document-classification-using-nbc-ABHINAVV02\Xp5DocClassifier\documents.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for row in reader:
        documents.append((row["text"], row["category"]))
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()
class_word_counts = defaultdict(lambda: defaultdict(int))
class_counts = defaultdict(int)
vocabulary = set()
for text, label in documents:
    class_counts[label] += 1
    words = preprocess(text)
    for word in words:
        class_word_counts[label][word] += 1
        vocabulary.add(word)
total_docs = len(documents)
vocab_size = len(vocabulary)
total_words_per_class = {}
for label in class_word_counts:
    total_words_per_class[label] = sum(class_word_counts[label].values())
def predict(text):
    words = preprocess(text)
    scores = {}
    for label in class_counts:
        log_prob = log(class_counts[label] / total_docs)
        for word in words:
            word_count = class_word_counts[label][word]
            total_words = total_words_per_class[label]
            likelihood = (word_count + 1) / (total_words + vocab_size)
            log_prob += log(likelihood)
        scores[label] = log_prob
    return max(scores, key=scores.get)
test_doc = "The team won the match in the stadium and scored goals"
prediction = predict(test_doc)
TP = TN = FP = FN = 0
for text, actual in documents:
    pred = predict(text)
    if actual == "Sports" and pred == "Sports": TP += 1
    elif actual == "Sports" and pred == "Politics": FN += 1
    elif actual == "Politics" and pred == "Sports": FP += 1
    elif actual == "Politics" and pred == "Politics": TN += 1
res = f"Test Document: {test_doc}\nPredicted Class: {prediction}\nConfusion Matrix: TP={TP}, TN={TN}, FP={FP}, FN={FN}"
print(res)


with open("MLLab\exp-05-document-classification-using-nbc-ABHINAVV02\Xp5DocClassifier\output.txt", "w") as f:
    f.write(res)
