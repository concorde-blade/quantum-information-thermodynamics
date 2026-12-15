"""七比特入门：直接从复数门、全密度矩阵和被动态排序计算。只用 NumPy。"""

import numpy as np


def kron(*ops):
    h = np.array(1.0)
    for x in ops:
        h = np.kron(h, x)
    return h


def gate(v, last):
    r = np.sqrt(1 - v)
    s = -1j * np.sqrt(v)
    return np.array([[1, 0, 0, 0], [0, r, s, 0], [0, s, r, 0], [0, 0, 0, last]])


def layer(n, t, br, u, a, b, theta):
    if t == 1:
        return kron(gate(a, 1), np.eye(2 ** (n - 2)))
    if t == 2:
        h = 1 if br == "C" else -1
        phase = np.diag(np.exp(1j * theta * np.array([0, h, h, 1 + h])))
        return kron(np.eye(2), phase @ gate(b, 1), np.eye(2 ** (n - 3)))
    k = (t - 1) % 2
    return kron(
        np.eye(2**k), *([gate(u, -1)] * ((n - k) // 2)), np.eye(2 ** ((n - k) % 2))
    )


def partial(r, keep):
    n = len(r).bit_length() - 1
    order = list(keep) + [j for j in range(n) if j not in keep]
    p = 2 ** len(keep)
    q = len(r) // p
    return (
        r.reshape((2,) * (2 * n))
        .transpose(order + [n + i for i in order])
        .reshape(p, q, p, q)
        .trace(axis1=1, axis2=3)
    )


def ergotropy(r):
    # 先按位数算能量，再把较大概率放到较低的能量上。
    e = np.array([i.bit_count() for i in range(len(r))])
    E = e @ r.diagonal().real
    passive = np.sort(e) @ np.linalg.eigvalsh(r)[::-1]
    return E, E - passive


def run(end, br, u=0.9999, a=0.5, b=0.0, theta=np.pi / 2):
    n = end + 1
    init = kron([0.1, 0.9], *([[0.75, 0.25]] * end))
    V = np.eye(len(init))
    for t in range(1, end + 1):
        V = layer(n, t, br, u, a, b, theta) @ V
        if t >= end - 1:
            yield (V * init) @ V.conj().T


if __name__ == "__main__":
    end = 6  # R=0..5，区外为6。改成8可检查另一台小装置，不要直接改成80！
    for br in "CY":
        for t, rho in zip([end - 1, end], run(end, br)):
            p = partial(rho, [0])[1, 1].real
            E, W = ergotropy(partial(rho, range(end)))
            print(f"{br}, t={t}: n0={p:.10f}, E_R={E:.10f}, W_R={W:.10f}")
