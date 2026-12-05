#!/usr/bin/env python3
"""Recipe B expert placement from measured routing heat (q4-run --heat-list output).

The card keeps the N experts picked most often over all layers (one global ranking: the decode cost of a CPU
expert is the same in every layer and layers run one after another, so the sum is what counts). Each layer's RAM
experts are spread over the NUMA nodes hottest-first onto the node with the least expected work so far (a node's
share is scaled by its worker count), so the nodes finish a layer together.

  q4-place-experts.py --heat heat-train.json --card 4908 --out place.json [--eval heat-eval.json]
      [--nodes 8] [--host-node 3 --host-workers 3 --workers 4] [--layers 40]

  q4-place-experts.py --heat heat-train.json --order-for place.json --out order.json
      the staging order (fe-q4 Q4_STAGE_ORDER) for an existing placement: {"layers": [[the layer's RAM experts,
      hottest first]]}

Writes {"layers": [[card experts of each layer]], "node": [L*256: -1 card, else node], "card": N, "hit_train": ..,
"hit_eval": ..} (fe-q4 Q4_RESIDENT and fe-q4cpu Placement read the same file) and prints the
share of routed picks that land on the card (train and held-out eval), per source, against a uniform placement.
"""
import argparse, json, sys

NE = 256


def load(path, layers):
    j = json.load(open(path))
    tot = [0] * (layers * NE)
    per = {}
    for src, v in j.items():
        c = v["counts"][: layers * NE]
        per[src] = (v.get("tokens", 0), c)
        for i, x in enumerate(c):
            tot[i] += x
    return tot, per


def hit(counts, card):
    s = sum(counts)
    return sum(counts[i] for i in card) / s if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heat", required=True)
    ap.add_argument("--eval")
    ap.add_argument("--card", type=int, help="experts kept on the card (all layers)")
    ap.add_argument("--order-for", help="write the staging order of this placement instead")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--nodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--host-node", type=int, default=3)
    ap.add_argument("--host-workers", type=int, default=3)
    a = ap.parse_args()
    L = a.layers
    tot, per = load(a.heat, L)
    if a.order_for:
        pl = json.load(open(a.order_for))
        lay = [sorted((e for e in range(NE) if e not in set(pl["layers"][l])), key=lambda e: (-tot[l * NE + e], e)) for l in range(L)]
        json.dump({"layers": lay, "placement": a.order_for.split("/")[-1]}, open(a.out, "w"))
        print(f"order: {sum(map(len, lay))} RAM experts over {L} layers -> {a.out}")
        return
    if a.card is None:
        sys.exit("--card or --order-for")
    order = sorted(range(L * NE), key=lambda i: (-tot[i], i))
    card = set(order[: a.card])
    node = [-1] * (L * NE)
    cap = [a.host_workers if n == a.host_node else a.workers for n in range(a.nodes)]
    for l in range(L):
        cpu = sorted((e for e in range(NE) if l * NE + e not in card), key=lambda e: (-tot[l * NE + e], e))
        load_ = [0.0] * a.nodes
        cnt = [0] * a.nodes
        for e in cpu:
            # expected work: the expert's heat (+1 so cold experts still spread), per worker of the node
            n = min(range(a.nodes), key=lambda k: ((load_[k] + tot[l * NE + e] + 1) / cap[k], cnt[k], k))
            node[l * NE + e] = n
            load_[n] += tot[l * NE + e] + 1
            cnt[n] += 1
    per_layer = [sum(1 for e in range(NE) if l * NE + e in card) for l in range(L)]
    out = {"layers": [[e for e in range(NE) if l * NE + e in card] for l in range(L)], "node": node, "card": a.card, "hit_train": hit(tot, card)}
    uni = a.card / (L * NE)
    print(f"card {a.card} of {L * NE} experts ({uni:.1%}); card experts per layer min {min(per_layer)} max {max(per_layer)}")
    print(f"train: {out['hit_train']:.2%} of routed picks on the card (uniform placement {uni:.1%})")
    for s, (t, c) in sorted(per.items()):
        print(f"  train {s:9s} {t:8d} tokens  card hit {hit(c, card):.2%}")
    if a.eval:
        et, eper = load(a.eval, L)
        out["hit_eval"] = hit(et, card)
        print(f"eval (held out): {out['hit_eval']:.2%}")
        for s, (t, c) in sorted(eper.items()):
            print(f"  eval  {s:9s} {t:8d} tokens  card hit {hit(c, card):.2%}")
        # oracle: the eval set's own top-N (upper bound for any placement)
        eo = set(sorted(range(L * NE), key=lambda i: (-et[i], i))[: a.card])
        print(f"eval oracle (placed from eval itself): {hit(et, eo):.2%}")
    json.dump(out, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
