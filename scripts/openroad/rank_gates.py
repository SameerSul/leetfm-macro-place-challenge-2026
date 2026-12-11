"""Rank Nangate combinational cells on failing register-to-register setup paths."""
from collections import defaultdict
import re


LOGIC = re.compile(r"(AND\d+|OR\d+|AOI\d+|OAI\d+|BUF|INV|MUX\d+|NAND\d+|NOR\d+|XNOR\d+|XOR\d+)_X(\d+)")


def select_gates(checks, masters, limit=16):
    scores = defaultdict(lambda: defaultdict(float))
    changes = {}
    for path in checks:
        group = path["path_group"]
        if path["slack"] >= 0 or group != path["target_clock"]:
            continue
        pins = path["source_path"]
        for src, dst in zip(pins, pins[1:]):
            if src["instance"] != dst["instance"]:
                continue
            delay = dst["arrival"] - src["arrival"]
            family = LOGIC.fullmatch(dst["cell"])
            if delay <= 0 or family is None:
                continue
            strength = int(family[2])
            for size in range(strength + 1, 2 * strength + 1):
                larger = f"{family[1]}_X{size}"
                if larger in masters:
                    inst = dst["instance"]
                    changes[inst] = (dst["cell"], larger)
                    scores[group][inst] += delay * -path["slack"] * 1e18
                    break
    chosen = set()
    for group in scores.values():
        chosen.update(sorted(group, key=lambda n: (-group[n], n))[:limit])
    return [(name, *changes[name]) for name in sorted(chosen)]
