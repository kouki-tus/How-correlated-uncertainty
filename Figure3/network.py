# generate_rrg.py
import networkx as nx
import random

N = 1000
K = 4
seed = 42

G = nx.random_regular_graph(d=K, n=N, seed=seed)

with open("adjacency_list.txt", "w") as f:
    for i in range(N):
        neighbors = list(G[i])
        f.write(" ".join(str(n) for n in neighbors) + "\n")
