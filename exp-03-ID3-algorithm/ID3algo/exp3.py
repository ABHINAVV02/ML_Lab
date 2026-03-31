import csv
import math
filepath="MLLab\exp-03-iterative-dichotomiser-3-algorithm-ABHINAVV02\ID3algo\Tennis.csv"
def read_csv(filename):
    with open(filename, 'r') as file:
        data = list(csv.reader(file))
    header = data[0]
    rows = data[1:]
    return header, rows
def entropy(data):
    yes = 0
    no = 0
    for row in data:
        if row[-1] == "Yes":
            yes += 1
        else:
            no += 1
    total = yes + no
    if yes == 0 or no == 0:
        return 0
    return -(yes/total)*math.log2(yes/total) - (no/total)*math.log2(no/total)
def info_gain(data, col):
    total_entropy = entropy(data)
    values = set(row[col] for row in data)
    new_entropy = 0
    for value in values:
        subset = []
        for row in data:
            if row[col] == value:
                subset.append(row)
        new_entropy += (len(subset)/len(data)) * entropy(subset)
    return total_entropy - new_entropy
def id3(data, header):
    labels = [row[-1] for row in data]
    if labels.count(labels[0]) == len(labels):
        return labels[0]
    if len(header) == 1:
        return labels[0]
    gains = []
    for i in range(len(header) - 1):
        gains.append(info_gain(data, i))
    best_index = gains.index(max(gains))
    best_attribute = header[best_index]
    tree = {best_attribute: {}}
    values = set(row[best_index] for row in data)
    for value in values:
        subset = []
        for row in data:
            if row[best_index] == value:
                subset.append(row[:best_index] + row[best_index+1:])
        new_header = header[:best_index] + header[best_index+1:]
        tree[best_attribute][value] = id3(subset, new_header)
    return tree
def classify(tree, header, sample):
    if not isinstance(tree, dict):
        return tree
    attribute = list(tree.keys())[0]
    index = header.index(attribute)
    value = sample[index]
    return classify(tree[attribute][value], header, sample)
header, data = read_csv(filepath)
decision_tree = id3(data, header)
sample = ["Sunny", "Cool", "High", "Strong"]
result = classify(decision_tree, header[:-1], sample)
res = f"Decision Tree: {decision_tree}\nNew Sample: {sample}\nPrediction: {result}"
print(res)

# to write output to a external file 
with open("MLLab\exp-03-iterative-dichotomiser-3-algorithm-ABHINAVV02\ID3algo\output.txt", "w") as f:
    f.write(res)
