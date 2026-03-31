import csv
with open("MLLab\exp-01-finds-algorithm-ABHINAVV02\Training_data.csv", "r", newline='') as file:
    data = list(csv.reader(file))
header = data[0]
data = data[1:]
attributes = data[0][:-1]
hypothesis = ['0'] * len(attributes)
if data[0][-1] == "Yes":
    hypothesis = attributes.copy()
for row in data[1:]:
    attributes = row[:-1]
    target = row[-1]
    if target == "Yes":
        for i in range(len(hypothesis)):
            if hypothesis[i] != attributes[i]:
                hypothesis[i] = "?"
res = f"Header: {header}\nFinal Hypothesis: {hypothesis}"
print(res)

# to write outputs in a separate file 
with open("MLLab\exp-01-finds-algorithm-ABHINAVV02\sample_output.txt", "w") as f:
    f.write(res)
