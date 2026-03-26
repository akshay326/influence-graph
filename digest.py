#!/usr/bin/env python3
"""Daily digest: surface random intellectual connections from the influence graph."""

import json
import os
import random
import sys

GRAPH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "influence_graph.json")


def load_graph():
    with open(GRAPH_FILE) as f:
        return json.load(f)


def digest(n=3, as_json=False):
    graph = load_graph()
    edges = graph["edges"]
    if len(edges) < n:
        n = len(edges)
    picks = random.sample(edges, n)

    if as_json:
        print(json.dumps(picks, indent=2))
        return

    print("Today's intellectual connections\n")
    for i, e in enumerate(picks, 1):
        print(f"  {i}. {e['from']} -> {e['to']}")
        if e.get("reason"):
            print(f"     {e['reason']}")
        print()

    stats = graph.get("nodes", [])
    print(f"Graph: {len(stats)} people, {len(edges)} connections")


def main():
    as_json = "--json" in sys.argv
    digest(as_json=as_json)


if __name__ == "__main__":
    main()
