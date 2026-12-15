from pathlib import Path
from math import log, sqrt
from fractions import Fraction
import numpy as np
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
Q = 0.25
P = 0.90
DEL = P - Q
S = Q * (1 - Q)
RS = sqrt(S)
LAM = DEL / S
LOW = (1 - P) / (1 - Q)
EYE = np.array([sqrt(1 - Q), 0.0, 0.0, sqrt(Q)])
Z = np.array([-sqrt(Q), 0.0, 0.0, sqrt(1 - Q)])
CASES = {"Z9999": (Fraction(1, 2), Fraction(0), Fraction(1, 2), Fraction(9999, 10000))}


def binary(x):
    return x * log(x / Q) + (1 - x) * log((1 - x) / (1 - Q))


F = binary(P)


def write(name, rows):
    rows = list(rows)
    with (DATA / (name + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def save(name, obj):
    (DATA / (name + ".json")).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item(),
            indent=2,
        )
        + "\n"
    )


def G(x, sign=-1):
    c, s = sqrt(1 - x), sqrt(x)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, sign]])


def kron(*ops):
    out = np.array(1.0)
    for op in ops:
        out = np.kron(out, op)
    return out
