"""Author-only co-authorship network analysis (NetworkX). Projection uses COAUTHORED_WITH only."""
from __future__ import annotations

import csv
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

SEED = 20261107


def build_projection(authors: list[dict[str, Any]], coauthor_edges: list[dict[str, Any]]) -> nx.Graph:
    g = nx.Graph()
    for a in authors:
        g.add_node(a["id"], name=a["name"], status=a["identity_status"])
    for e in coauthor_edges:
        a, b = e["from"], e["to"]
        if a == b:
            continue
        if g.has_edge(a, b):  # should not happen (canonical pairs) - keep the max evidence
            g[a][b]["paper_ids"] = sorted(set(g[a][b]["paper_ids"]) | set(e["evidence_paper_ids"]))
        else:
            g.add_edge(a, b, paper_ids=list(e["evidence_paper_ids"]))
        g[a][b]["weight"] = len(g[a][b]["paper_ids"])
    return g


def basic_stats(g: nx.Graph) -> dict[str, Any]:
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    lcc = comps[0] if comps else set()
    n = g.number_of_nodes()
    return {
        "authors_total": n, "edges": g.number_of_edges(), "isolates": nx.number_of_isolates(g),
        "connected_components": len(comps), "lcc_size": len(lcc),
        "lcc_ratio_of_all_authors": round(len(lcc) / n, 4) if n else 0.0,
        "density": round(nx.density(g), 6) if n > 1 else 0.0,
        "component_size_top10": [len(c) for c in comps[:10]],
        "mean_degree": round(2 * g.number_of_edges() / n, 3) if n else 0.0,
    }


def top_by(g: nx.Graph, score: dict[str, float], k: int = 10) -> list[dict[str, Any]]:
    rows = []
    for node, s in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]:
        papers = sorted({p for nb in g[node] for p in g[node][nb]["paper_ids"]})
        rows.append({"author_id": node, "name": g.nodes[node].get("name"), "score": round(float(s), 6),
                     "degree": g.degree(node), "weighted_degree": g.degree(node, weight="weight"),
                     "evidence_paper_ids": papers[:5], "n_papers_with_coauthors": len(papers)})
    return rows


def communities(g: nx.Graph, seed: int = SEED) -> dict[str, Any]:
    h = g.subgraph([n for n in g if g.degree(n) > 0]).copy()
    if h.number_of_edges() == 0:
        return {"method": "none", "n_communities": 0, "modularity": None, "communities": []}
    try:
        comms = nx.community.louvain_communities(h, weight="weight", seed=seed)
        method = "louvain (networkx.community.louvain_communities, weight=shared papers)"
    except AttributeError:
        comms = nx.community.greedy_modularity_communities(h, weight="weight")
        method = "greedy_modularity_communities (fallback)"
    comms = sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c[0]))
    mod = nx.community.modularity(h, comms, weight="weight")
    return {"method": method, "seed": seed, "n_communities": len(comms), "modularity": round(mod, 4),
            "nodes_considered": h.number_of_nodes(), "size_top10": [len(c) for c in comms[:10]],
            "communities": comms}


def path_with_evidence(g: nx.Graph, a: str, b: str) -> dict[str, Any] | None:
    try:
        path = nx.shortest_path(g, a, b)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    hops = [{"from": u, "from_name": g.nodes[u].get("name"), "to": v, "to_name": g.nodes[v].get("name"),
             "evidence_paper_ids": g[u][v]["paper_ids"]} for u, v in zip(path, path[1:])]
    return {"source": a, "target": b, "length": len(path) - 1, "hops": hops}


def avg_shortest_path(g: nx.Graph, max_exact: int, rng: random.Random, n_sources: int) -> tuple[float, str]:
    n = g.number_of_nodes()
    if n <= max_exact:
        return nx.average_shortest_path_length(g), "exact"
    nodes = sorted(g.nodes())
    srcs = rng.sample(nodes, min(n_sources, n))
    tot, cnt = 0, 0
    for s in srcs:
        d = nx.single_source_shortest_path_length(g, s)
        tot += sum(d.values())
        cnt += len(d) - 1
    return tot / cnt, f"approx: BFS from {len(srcs)} random sources (seeded)"


def whole_network_distance(g: nx.Graph) -> dict[str, Any]:
    """Distance descriptors that remain defined when the network is disconnected.

    A single average shortest path over all node pairs is undefined for a disconnected
    graph.  We therefore report the reachable-pair fraction, component-weighted mean
    path, harmonic mean over reachable pairs, and global efficiency (unreachable pairs
    contribute zero).  These are descriptive distance summaries, not a small-world claim.
    """
    n = g.number_of_nodes()
    if n <= 1:
        return {
            "nodes": n,
            "reachable_pair_fraction": 0.0,
            "reachable_pairs_ordered": 0,
            "all_pairs_ordered": 0,
            "component_weighted_average_shortest_path": None,
            "harmonic_path_length_reachable": None,
            "global_efficiency": 0.0,
        }
    reachable_pairs = 0
    distance_sum = 0.0
    reciprocal_sum = 0.0
    for component in nx.connected_components(g):
        size = len(component)
        reachable_pairs += size * (size - 1)
        subgraph = g.subgraph(component)
        for _source, distances in nx.all_pairs_shortest_path_length(subgraph):
            for distance in distances.values():
                if distance:
                    distance_sum += distance
                    reciprocal_sum += 1.0 / distance
    all_pairs = n * (n - 1)
    return {
        "nodes": n,
        "reachable_pair_fraction": round(reachable_pairs / all_pairs, 4),
        "reachable_pairs_ordered": reachable_pairs,
        "all_pairs_ordered": all_pairs,
        "component_weighted_average_shortest_path": round(distance_sum / reachable_pairs, 4)
        if reachable_pairs else None,
        "harmonic_path_length_reachable": round(reachable_pairs / reciprocal_sum, 4)
        if reciprocal_sum else None,
        "global_efficiency": round(reciprocal_sum / all_pairs, 6),
    }


def small_world(
    g: nx.Graph,
    n_random: int = 5,
    seed: int = SEED,
    max_exact: int = 3000,
    n_sources: int = 400,
    *,
    graph_description: str = "LCC of author-only co-authorship projection (unweighted)",
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    whole_distance = whole_network_distance(g)
    comps = sorted(nx.connected_components(g), key=len, reverse=True)
    if not comps or len(comps[0]) < 10:
        return {"status": "undetermined", "reason": "LCC too small", "whole_network_distance": whole_distance}
    # Reproducibility: build the LCC explicitly with integer labels instead of
    # g.subgraph(...). nx.Graph.subgraph internally iterates a *set* of the requested
    # nodes, so its node order (and therefore the seeded double-edge-swap sequence below)
    # would vary between processes because of Python's string-hash randomization.
    # Sorted names -> labels 0..n-1 and edges copied in g's fixed iteration order make
    # the random baseline byte-reproducible across runs and machines.
    names = sorted(comps[0])
    label = {name: i for i, name in enumerate(names)}
    lcc = nx.Graph()
    lcc.add_nodes_from(range(len(names)))
    for u, v in g.edges():
        if u in label and v in label:
            lcc.add_edge(label[u], label[v])
    rng = random.Random(seed)
    c_obs = nx.average_clustering(lcc)
    l_obs, l_method = avg_shortest_path(lcc, max_exact, random.Random(seed), n_sources)
    rand = []
    m = lcc.number_of_edges()
    for i in range(n_random):
        s = seed + i + 1
        r = None
        swaps_used = None
        for requested_swaps in (10 * m, 5 * m, m):
            candidate = lcc.copy()
            try:
                nx.double_edge_swap(
                    candidate,
                    nswap=requested_swaps,
                    max_tries=max(100 * m, 10 * requested_swaps, 1000),
                    seed=s,
                )
            except nx.NetworkXAlgorithmError:
                continue
            r = candidate
            swaps_used = requested_swaps
            break
        if r is None:
            continue
        if not nx.is_connected(r):
            r = nx.Graph(r.subgraph(max(nx.connected_components(r), key=len)))
        c_r = nx.average_clustering(r)
        l_r, _ = avg_shortest_path(r, max_exact, random.Random(s), n_sources)
        random_record = {"seed": s, "nodes": r.number_of_nodes(), "C": c_r, "L": l_r}
        if swaps_used != 10 * m:
            random_record["swaps"] = swaps_used
        rand.append(random_record)
    if not rand:
        return {
            "status": "undetermined",
            "reason": "degree-preserving randomization infeasible for this constrained LCC",
            "lcc_nodes": lcc.number_of_nodes(),
            "lcc_edges": m,
            "C_obs": round(c_obs, 4),
            "L_obs": round(l_obs, 4),
            "L_method": l_method,
            "whole_network_distance": whole_distance,
        }
    c_rand = sum(x["C"] for x in rand) / len(rand)
    l_rand = sum(x["L"] for x in rand) / len(rand)
    c_rand_std = statistics.pstdev(x["C"] for x in rand)
    l_rand_std = statistics.pstdev(x["L"] for x in rand)
    # Add-one smoothing keeps a finite Monte Carlo null ensemble from reporting p=0.
    c_empirical_p_ge_obs = (1 + sum(x["C"] >= c_obs for x in rand)) / (len(rand) + 1)
    sigma = (c_obs / c_rand) / (l_obs / l_rand) if c_rand > 0 and l_rand > 0 else None
    verdict = "undetermined"
    if sigma is not None:
        in_band = sigma > 1 and c_obs > 2 * c_rand and l_obs <= 1.5 * l_rand
        verdict = ("small-world indication (sigma>1, C>>C_rand, L close to L_rand)"
                   if in_band else "outside the small-world decision band")
    _ = rng
    default_limitations = [
        "Multi-author papers create cliques that mechanically raise clustering.",
        "Sampled corpus (~1k papers) defines the scope of the observed collaboration network.",
        "The whole-network descriptors include disconnected pairs; the LCC null comparison is not a global-network proof.",
        "No significance test performed; sigma is descriptive only.",
    ]
    return {"status": "computed", "graph": graph_description,
            "lcc_nodes": lcc.number_of_nodes(), "lcc_edges": m,
            "C_obs": round(c_obs, 4), "L_obs": round(l_obs, 4), "L_method": l_method,
            "random_model": "degree-preserving double-edge swap (10*m swaps), LCC kept if disconnected",
            "n_random": len(rand), "random_graphs": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in rand],
            "C_rand": round(c_rand, 4), "L_rand": round(l_rand, 4),
            "C_rand_std": round(c_rand_std, 4), "L_rand_std": round(l_rand_std, 4),
            "C_empirical_p_ge_obs": round(c_empirical_p_ge_obs, 4),
            "L_obs_over_L_rand": round(l_obs / l_rand, 4) if l_rand else None,
            "sigma": round(sigma, 3) if sigma is not None else None, "verdict": verdict,
            "whole_network_distance": whole_distance,
            "limitations": limitations if limitations is not None else default_limitations}


def core_decomposition(g: nx.Graph, top_communities: list[list[str]] | None = None) -> dict[str, Any]:
    """k-core decomposition — the network's densest kernel ("hạt nhân").

    core_number(n) is the largest k such that n sits inside a k-core: a maximal subgraph
    where every node has at least k neighbours within the subgraph. The highest k-core is
    the most tightly interconnected kernel of the projection. For each community passed in
    (list of member ids, largest first), the kernel members are the nodes with the highest
    core number, ties broken by weighted degree then id.
    """
    if g.number_of_edges() == 0:
        return {"method": "none", "max_core": 0, "kernel_size": 0, "kernel_edges": 0,
                "kernel_density": 0.0, "kernel_members": [], "core_histogram": {},
                "community_kernels": []}
    core = nx.core_number(g)
    max_core = max(core.values())
    kernel_nodes = [n for n, k in core.items() if k == max_core]
    kernel_sub = g.subgraph(kernel_nodes)

    def rank_key(n: str) -> tuple[int, int, str]:
        return (-core[n], -g.degree(n, weight="weight"), n)

    kernel_members = [
        {"author_id": n, "name": g.nodes[n].get("name"), "core": core[n],
         "degree": g.degree(n), "weighted_degree": g.degree(n, weight="weight")}
        for n in sorted(kernel_nodes, key=rank_key)[:10]
    ]
    histogram = {str(k): v for k, v in sorted(Counter(core.values()).items())}
    community_kernels = []
    for i, members in enumerate(top_communities or []):
        ranked = sorted(members, key=rank_key)
        community_kernels.append({
            "community": i,
            "max_core": core[ranked[0]] if ranked else 0,
            "kernel_members": [g.nodes[n].get("name") for n in ranked[:5]],
        })
    return {"method": "k-core decomposition (networkx.core_number, unweighted)",
            "max_core": max_core, "kernel_size": len(kernel_nodes),
            "kernel_edges": kernel_sub.number_of_edges(),
            "kernel_density": round(nx.density(kernel_sub), 4) if len(kernel_nodes) > 1 else 0.0,
            "kernel_members": kernel_members, "core_histogram": histogram,
            "community_kernels": community_kernels}


def degree_distribution(g: nx.Graph) -> list[tuple[int, int]]:
    return sorted(Counter(d for _, d in g.degree()).items())


def write_pairs_csv(g: nx.Graph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["min_author_id", "max_author_id", "shared_count", "paper_ids"])
        for u, v, d in sorted((min(u, v), max(u, v), d) for u, v, d in g.edges(data=True)):
            w.writerow([u, v, d["weight"], "|".join(d["paper_ids"])])
