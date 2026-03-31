import csv
with open("MLLab\exp-02-candidate-elimination-algorithm-ABHINAVV02\weather.csv", 'r') as file:
    reader = csv.reader(file)
    data = list(reader)
header = data[0]
examples = data[1:]
num_attr = len(header) - 1
S = ['0'] * num_attr
G = [['?'] * num_attr]
for row in examples:
    attributes = row[:-1]
    label = row[-1]
    if label == 'Yes':
        for i in range(num_attr):
            if S[i] == '0':
                S[i] = attributes[i]
            elif S[i] != attributes[i]:
                S[i] = '?'
        new_G = []
        for g in G:
            is_consistent = True
            for i in range(num_attr):
                if g[i] != '?' and g[i] != attributes[i]:
                    is_consistent = False
                    break
            if is_consistent:
                new_G.append(g)
        G = new_G
    else:
        new_G = []
        for g in G:
            covers_negative = True
            for i in range(num_attr):
                if g[i] != '?' and g[i] != attributes[i]:
                    covers_negative = False
                    break
            if not covers_negative:
                new_G.append(g)
            else:
                for i in range(num_attr):
                    if g[i] == '?' and S[i] != '?' and S[i] != attributes[i]:
                        specialized = g.copy()
                        specialized[i] = S[i]
                        if specialized not in new_G:
                            new_G.append(specialized)
        G = new_G
    final_G = []
    for g in G:
        more_specific = False
        for h in G:
            if g != h:
                is_more_general = True
                for i in range(num_attr):
                    if h[i] != '?' and h[i] != g[i]:
                        is_more_general = False
                        break
                if is_more_general:
                    more_specific = True
                    break
        if not more_specific:
            final_G.append(g)
    G = final_G
res = f"Final Specific Boundary (S): {S}\nFinal General Boundary (G): {G}"
print(res)
# to write outputs to a separate file 
with open("MLLab\exp-02-candidate-elimination-algorithm-ABHINAVV02\output.txt", "w") as f:
    f.write(res)
