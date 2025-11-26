from heuristic import verifier_score

total_score = 0
average_score = 0
examples = []

with open("output2.txt", "r", encoding="utf-8") as f:
    data = f.readlines()

    for line in data:
        line = line.strip()
        #print("INSIDE LOOP")
        #print("DEBUG line", line)
        if not line:
            continue
        s = verifier_score(line)
        if(s >= 6):
            examples.append(line)
        total_score += s
        #print("DEBUG score:",pr,"count", compute_reward(line))
average_score = total_score / 50
print("average score of output is ", average_score)
print("representive examples:")
for text in examples:
    print("TEXT: ",text)