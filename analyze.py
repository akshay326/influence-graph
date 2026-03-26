#!/usr/bin/env python3
"""Analyze the influence graph: paths, bridges, clusters."""

import json
import os
import sys
from collections import defaultdict, deque

GRAPH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "influence_graph.json")


def load():
    with open(GRAPH_FILE) as f:
        return json.load(f)


def build_adj(data):
    """Undirected adjacency list."""
    adj = defaultdict(set)
    for e in data["edges"]:
        adj[e["from"]].add(e["to"])
        adj[e["to"]].add(e["from"])
    return adj


def shortest_path(adj, a, b):
    """BFS shortest path between two nodes."""
    queue = deque([[a]])
    visited = {a}
    while queue:
        path = queue.popleft()
        if path[-1] == b:
            return path
        for nb in adj[path[-1]]:
            if nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return None


def betweenness_bridges(data, adj, sample=200):
    """Approximate betweenness centrality via sampled BFS. Returns top 10."""
    import random
    nodes = [n["id"] for n in data["nodes"]]
    counts = defaultdict(int)
    sources = random.sample(nodes, min(sample, len(nodes)))
    for src in sources:
        # BFS tree
        parent = {src: None}
        queue = deque([src])
        while queue:
            cur = queue.popleft()
            for nb in adj[cur]:
                if nb not in parent:
                    parent[nb] = cur
                    queue.append(nb)
        # Trace paths back, count intermediaries
        for target in parent:
            cur = target
            while parent[cur] is not None:
                cur = parent[cur]
                if cur != src:
                    counts[cur] += 1
    top = sorted(counts.items(), key=lambda x: -x[1])[:10]
    return top


def clusters_without_hubs(data, adj):
    """Remove top-5 hubs, find connected components."""
    degree = {n["id"]: len(adj[n["id"]]) for n in data["nodes"]}
    hubs = sorted(degree, key=degree.get, reverse=True)[:5]
    hub_set = set(hubs)

    visited = set()
    components = []
    for n in data["nodes"]:
        nid = n["id"]
        if nid in hub_set or nid in visited:
            continue
        # BFS
        comp = []
        queue = deque([nid])
        visited.add(nid)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited and nb not in hub_set:
                    visited.add(nb)
                    queue.append(nb)
        components.append(comp)

    components.sort(key=len, reverse=True)
    return hubs, components


def main():
    data = load()
    adj = build_adj(data)
    nodes = [n["id"] for n in data["nodes"]]
    print(f"Graph: {len(nodes)} nodes, {len(data['edges'])} edges\n")

    # 1. Bridge nodes
    print("=== BRIDGE NODES (highest betweenness centrality) ===")
    bridges = betweenness_bridges(data, adj)
    for rank, (name, score) in enumerate(bridges, 1):
        print(f"  {rank}. {name} (score: {score})")

    # 2. Clusters
    print("\n=== CLUSTERS (after removing top-5 hubs) ===")
    hubs, components = clusters_without_hubs(data, adj)
    print(f"  Hubs removed: {', '.join(hubs)}")
    print(f"  Components: {len(components)}")
    for i, comp in enumerate(components[:8]):
        label = ", ".join(comp[:5])
        if len(comp) > 5:
            label += f", ... (+{len(comp)-5})"
        print(f"  {i+1}. [{len(comp)} nodes] {label}")

    # 3. Surprising paths
    print("\n=== SURPRISING PATHS ===")
    pairs = [
        ("Buddha", "Alan Turing"),
        ("Aristotle", "Noam Chomsky"),
        ("Laozi", "Albert Einstein"),
        ("Plato", "John von Neumann"),
        ("Confucius", "Claude Shannon"),
    ]
    for a, b in pairs:
        if a not in adj or b not in adj:
            continue
        path = shortest_path(adj, a, b)
        if path:
            print(f"  {a} → {b} ({len(path)-1} steps): {' → '.join(path)}")

    # CLI mode: custom path
    if len(sys.argv) == 3:
        a, b = sys.argv[1], sys.argv[2]
        print(f"\n=== CUSTOM PATH: {a} → {b} ===")
        path = shortest_path(adj, a, b)
        if path:
            print(f"  {' → '.join(path)} ({len(path)-1} steps)")
        else:
            print(f"  No path found")


if __name__ == "__main__":
    main()
