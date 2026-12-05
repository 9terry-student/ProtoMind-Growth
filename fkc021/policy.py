"""Native contextual learning over paired constructive experiences."""
from .source import PARAMS


def nearest(memory, features):
    weights = PARAMS["distance_weights"]
    comparable = []
    for row in memory:
        distance = sum(w*abs(a-b) for w,a,b in zip(weights,features,row["features"],strict=True))
        comparable.append((distance,row["label"]))
    return sorted(comparable,key=lambda item:item[0])[:PARAMS["gate_neighbors"]]


def should_replay(labels):
    return sum(v>0 for v in labels)>sum(v<0 for v in labels)


def pick(policy, profiles, memory):
    if policy == "first":
        return 0
    if policy == "upper_gap" or not memory:
        return max(range(len(profiles)),key=lambda i:profiles[i]["upper_gap"])

    def investigation(i):
        profile = profiles[i]
        nearby = nearest(memory,profile["features"])
        positive = sum(label>0 for _,label in nearby)
        nonpositive = len(nearby)-positive
        return min(positive,nonpositive), nearby[0][0], profile["upper_gap"]

    return max(range(len(profiles)),key=investigation)
