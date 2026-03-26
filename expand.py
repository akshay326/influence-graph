#!/usr/bin/env python3
"""Expand an influence graph using LLM-powered influence discovery."""

import json
import os
import random
import shutil
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

GRAPH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "influence_graph.json")
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    print("Error: OPENROUTER_API_KEY environment variable required")
    sys.exit(1)
MODEL = "google/gemini-3.1-flash-lite-preview"
FALLBACK_MODEL = "moonshotai/kimi-k2.5"
MAX_NODES = 1200  # Hard cap — 1010 is enough, buffer for organic growth only
API_CALLS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".api_calls_today")
DAILY_API_LIMIT = 20

_lock = threading.Lock()


def load_graph():
    with open(GRAPH_FILE) as f:
        return json.load(f)


def save_graph(graph):
    """Atomic write: tmp file then os.replace."""
    tmp = GRAPH_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(graph, f, indent=2)
    os.replace(tmp, GRAPH_FILE)


def daily_backup(graph):
    """Create one backup per day."""
    bak = GRAPH_FILE.replace(".json", f".{date.today().isoformat()}.bak.json")
    if not os.path.exists(bak):
        with open(bak, "w") as f:
            json.dump(graph, f, indent=2)
        print(f"Backup: {bak}")


def get_api_calls_today():
    """Read today's API call count."""
    try:
        with open(API_CALLS_FILE) as f:
            data = json.load(f)
            if data.get("date") == date.today().isoformat():
                return data.get("count", 0)
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return 0


def increment_api_calls():
    """Increment today's API call counter."""
    count = get_api_calls_today() + 1
    with open(API_CALLS_FILE, "w") as f:
        json.dump({"date": date.today().isoformat(), "count": count}, f)
    return count


def normalize_name(name, existing_names):
    """Match on last-name + first-initial to catch duplicates like 'Nietzsche' vs 'Friedrich Nietzsche'."""
    name = name.strip()
    parts = name.split()
    if not parts:
        return name
    last = parts[-1].lower()
    first_init = parts[0][0].lower() if parts[0] else ""
    for existing in existing_names:
        eparts = existing.split()
        if not eparts:
            continue
        elast = eparts[-1].lower()
        efirst_init = eparts[0][0].lower() if eparts[0] else ""
        # Same last name + same first initial = same person
        if elast == last and efirst_init == first_init:
            return existing
        # Single-word name matches a last name
        if len(parts) == 1 and elast == last:
            return existing
    return name


def fetch_image(name):
    """Fetch a portrait thumbnail URL from Wikipedia's pageimages API. Returns URL or None."""
    try:
        safe = urllib.request.quote(name)
        url = f"https://en.wikipedia.org/w/api.php?action=query&titles={safe}&prop=pageimages&format=json&pithumbsize=200&redirects=1"
        req = urllib.request.Request(url, headers={"User-Agent": "InfluenceGraph/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            thumb = page.get("thumbnail", {}).get("source")
            if thumb:
                return thumb
    except Exception:
        pass
    return None


def get_influences(person: str, graph: dict, model: str = MODEL) -> list[dict]:
    """Ask LLM for top 5 intellectual influences on a person."""
    # Include existing graph names for connectivity bias
    existing = [n["id"] for n in graph["nodes"]]
    sample = random.sample(existing, min(10, len(existing)))
    hint = ", ".join(sample)

    prompt = (
        f"Who were the top 5 intellectual influences on {person}? "
        "Use full canonical English names (e.g. 'Friedrich Nietzsche' not 'Nietzsche'). "
        f"Some people already in our graph: {hint}. Prefer well-known figures when possible. "
        "Return ONLY a JSON array of objects with 'name' (string) and 'reason' (short string, under 15 words). "
        "No markdown, no explanation, just the JSON array."
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
    }).encode()

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    increment_api_calls()
    content = data["choices"][0]["message"]["content"].strip()
    # Strip markdown fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    # Strip <think> tags if present
    if "<think>" in content:
        content = content.split("</think>")[-1].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(content)


def expand_person(graph: dict, person: str, skip_budget: bool = False, node_cap: int = MAX_NODES) -> int:
    """Expand a single person. Returns number of new nodes added."""
    node = next((n for n in graph["nodes"] if n["id"] == person), None)
    if not node:
        print(f"  {person} not in graph, skipping")
        return 0
    if node["expanded"]:
        return 0

    # Check budget
    if not skip_budget and get_api_calls_today() >= DAILY_API_LIMIT:
        print(f"  Daily API limit ({DAILY_API_LIMIT}) reached, skipping {person}")
        return 0

    # Check node cap
    if len(graph["nodes"]) >= node_cap:
        print(f"  Node cap ({node_cap}) reached, skipping {person}")
        return 0

    print(f"  Expanding {person}...")
    influences = None
    for model in [MODEL, FALLBACK_MODEL]:
        try:
            influences = get_influences(person, graph, model)
            break
        except Exception as e:
            print(f"  {model} failed for {person}: {e}")
    if not influences:
        print(f"  All models failed for {person}")
        return 0

    with _lock:
        node_ids = {n["id"] for n in graph["nodes"]}
        added = 0
        new_depth = node["depth"] + 1
        for inf in influences:
            name = normalize_name(inf["name"], node_ids)
            reason = inf.get("reason", "")
            if name not in node_ids:
                graph["nodes"].append({"id": name, "depth": new_depth, "expanded": False, "image": None})
                node_ids.add(name)
                added += 1
            edge_exists = any(e["from"] == person and e["to"] == name for e in graph["edges"])
            if not edge_exists:
                graph["edges"].append({"from": person, "to": name, "reason": reason})
        node["expanded"] = True
        save_graph(graph)

    print(f"    +{added} new nodes from {person}")
    return added


def expand_all(graph: dict):
    """Expand all unexpanded nodes in parallel."""
    for depth_pass in range(3):
        unexpanded = [n for n in graph["nodes"] if not n["expanded"]]
        if not unexpanded:
            print("No more nodes to expand")
            break
        if len(graph["nodes"]) >= MAX_NODES:
            print(f"Node cap ({MAX_NODES}) reached")
            break
        print(f"\n--- Pass {depth_pass + 1} ({len(unexpanded)} nodes) ---")
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(expand_person, graph, n["id"]): n["id"] for n in unexpanded}
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    print(f"  Error: {e}")


def score_node(node, graph):
    """Score a node for smart-dive selection. Higher = more interesting."""
    depth_score = max(0, 3 - node["depth"]) * 10  # prefer shallow
    connections = sum(1 for e in graph["edges"] if e["from"] == node["id"] or e["to"] == node["id"])
    conn_score = connections * 5  # prefer well-connected
    jitter = random.random() * 8  # small random factor
    return depth_score + conn_score + jitter


def smart_dive(graph: dict, count: int):
    """Expand N best-scored unexpanded nodes."""
    unexpanded = [n for n in graph["nodes"] if not n["expanded"]]
    if not unexpanded:
        print("All nodes expanded!")
        return

    # Score and sort
    scored = [(score_node(n, graph), n) for n in unexpanded]
    scored.sort(key=lambda x: x[0], reverse=True)
    picks = [n for _, n in scored[:count]]

    print(f"Smart dive: {', '.join(p['id'] for p in picks)}")
    for pick in picks:
        added = expand_person(graph, pick["id"])
        if added > 0:
            new_edges = [e for e in graph["edges"] if e["from"] == pick["id"]]
            if new_edges:
                e = random.choice(new_edges)
                print(f"\n  Did you know? {pick['id']} was influenced by {e['to']}")
                print(f"  Reason: {e['reason']}")
    print(f"\nGraph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")


def random_dive(graph: dict):
    """Expand one random unexpanded node and print a discovery."""
    unexpanded = [n for n in graph["nodes"] if not n["expanded"]]
    if not unexpanded:
        print("All nodes expanded!")
        return
    pick = random.choice(unexpanded)
    print(f"Random dive: {pick['id']} (depth {pick['depth']})")
    added = expand_person(graph, pick["id"])
    if added > 0:
        new_edges = [e for e in graph["edges"] if e["from"] == pick["id"]]
        if new_edges:
            e = random.choice(new_edges)
            print(f"\n  Did you know? {pick['id']} was influenced by {e['to']}")
            print(f"  Reason: {e['reason']}")
    print(f"\nGraph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")


def blitz(graph: dict, target: int):
    """Expand all unexpanded nodes in waves until target node count reached."""
    rnd = 0
    while len(graph["nodes"]) < target:
        unexpanded = [n for n in graph["nodes"] if not n["expanded"]]
        if not unexpanded:
            print("No more unexpanded nodes")
            break
        rnd += 1
        print(f"\n=== Blitz round {rnd}: {len(unexpanded)} to expand, {len(graph['nodes'])} nodes, {len(graph['edges'])} edges ===")
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = {pool.submit(expand_person, graph, n["id"], skip_budget=True, node_cap=target): n["id"] for n in unexpanded}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:
                    print(f"  Error: {e}")
        save_graph(graph)
    print(f"\nBlitz done: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")


def backfill_images(graph: dict):
    """Fetch images for all nodes missing them."""
    missing = [n for n in graph["nodes"] if not n.get("image")]
    if not missing:
        print("All nodes have images")
        return
    print(f"Backfilling images for {len(missing)} nodes...")

    def fetch_for_node(node):
        url = fetch_image(node["id"])
        if url:
            node["image"] = url
            print(f"  Got image: {node['id']}")
        return url

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(fetch_for_node, n): n["id"] for n in missing}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f"  Image error: {e}")

    save_graph(graph)
    got = sum(1 for n in missing if n.get("image"))
    print(f"  Fetched {got}/{len(missing)} images")


def main():
    graph = load_graph()
    daily_backup(graph)

    # Ensure all nodes have image field
    for node in graph["nodes"]:
        if "image" not in node:
            node["image"] = None

    if len(sys.argv) < 2:
        print("Usage: python expand.py <person_name>")
        print("       python expand.py --expand-all")
        print("       python expand.py --random-dive")
        print("       python expand.py --smart-dive N")
        print("       python expand.py --blitz N")
        print("       python expand.py --backfill-images")
        sys.exit(1)

    if sys.argv[1] == "--blitz":
        target = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
        blitz(graph, target)
    elif sys.argv[1] == "--expand-all":
        expand_all(graph)
    elif sys.argv[1] == "--random-dive":
        random_dive(graph)
    elif sys.argv[1] == "--smart-dive":
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        smart_dive(graph, count)
    elif sys.argv[1] == "--backfill-images":
        backfill_images(graph)
    else:
        person = " ".join(sys.argv[1:])
        expand_person(graph, person)

    save_graph(graph)
    print(f"\nGraph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")
    print(f"API calls today: {get_api_calls_today()}/{DAILY_API_LIMIT}")


if __name__ == "__main__":
    main()
