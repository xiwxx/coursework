# -*- coding: utf-8 -*-
"""Построение графиков: частичные суммы, остаток, члены ряда, анимация."""

import io

import numpy as np
import plotly.graph_objects as go
from PIL import Image

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
          "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]


def fig_partial_sums(sums: dict, xs: np.ndarray, n_list):
    """График частичных сумм S_n(x) для нескольких n."""
    fig = go.Figure()
    shown = 0
    for n in n_list:
        if n not in sums:
            continue
        fig.add_trace(go.Scatter(
            x=xs, y=np.clip(sums[n], -1e6, 1e6), mode="lines",
            name=f"S_{n}(x)", line=dict(color=COLORS[shown % len(COLORS)])))
        shown += 1
    fig.update_layout(
        title="Частичные суммы S_n(x)",
        xaxis_title="x", yaxis_title="S_n(x)",
        template="plotly_white", hovermode="x")
    return fig


def fig_remainder(sums: dict, S: np.ndarray, xs: np.ndarray, n_list, logy=True):
    """График остатка |R_n(x)| = |S(x) − S_n(x)|."""
    fig = go.Figure()
    shown = 0
    for n in n_list:
        if n not in sums:
            continue
        R = np.abs(S - sums[n])
        R = np.where(np.isnan(R), 0.0, np.clip(R, 0, 1e12))
        fig.add_trace(go.Scatter(
            x=xs, y=R, mode="lines", name=f"|R_{n}(x)|",
            line=dict(color=COLORS[shown % len(COLORS)])))
        shown += 1
    fig.update_layout(
        title="Остаток ряда |R_n(x)|",
        xaxis_title="x", yaxis_title="|R_n(x)|",
        template="plotly_white", hovermode="x")
    if logy:
        fig.update_yaxes(type="log")
    return fig


def fig_terms(terms: dict, xs: np.ndarray):
    """График членов ряда a_n(x)."""
    fig = go.Figure()
    for i, (n, y) in enumerate(sorted(terms.items())):
        fig.add_trace(go.Scatter(
            x=xs, y=np.clip(y, -1e6, 1e6), mode="lines",
            name=f"a_{n}(x)", line=dict(color=COLORS[i % len(COLORS)])))
    fig.update_layout(
        title="Члены ряда a_n(x)",
        xaxis_title="x", yaxis_title="a_n(x)",
        template="plotly_white", hovermode="x")
    return fig


def fig_animation(sums: dict, xs: np.ndarray, n_frames: int = 24):
    """Анимация роста n: кадры — накопление частичных сумм S_n(x).

    Возвращает plotly-рисунок со встроенной кнопкой Play/Pause.
    """
    keys = sorted(sums.keys())
    step = max(1, len(keys) // n_frames)
    frame_keys = keys[::step]
    if frame_keys[-1] != keys[-1]:
        frame_keys.append(keys[-1])
    fig = go.Figure()
    for k in frame_keys[:1]:
        fig.add_trace(go.Scatter(
            x=xs, y=np.clip(sums[k], -1e6, 1e6), mode="lines",
            name=f"S_{k}(x)", line=dict(color="#1f77b4")))
    fig.frames = [
        go.Frame(data=[go.Scatter(
            x=xs, y=np.clip(sums[k], -1e6, 1e6),
            name=f"S_{k}(x)")], name=str(k))
        for k in frame_keys[1:]
    ]
    # накопление кривых предыдущих сумм для наглядности
    fig.update_layout(
        title="Анимация: рост числа членов n",
        xaxis_title="x", yaxis_title="S_n(x)",
        template="plotly_white",
        updatemenus=[dict(
            type="buttons", direction="left", x=0.0, y=1.15,
            buttons=[dict(label="▶", method="animate",
                          args=[None, dict(frame=dict(duration=350, redraw=True),
                                           fromcurrent=True)]),
                     dict(label="⏸", method="animate",
                          args=[[None], dict(mode="immediate",
                                             frame=dict(redraw=True))])])])
    return fig


def export_gif(sums: dict, xs: np.ndarray, path: str, n_frames: int = 16,
               duration_ms: int = 400):
    """Экспорт анимации в GIF (кадры рендерятся через kaleido)."""
    keys = sorted(sums.keys())
    step = max(1, len(keys) // n_frames)
    frame_keys = keys[::step]
    if frame_keys[-1] != keys[-1]:
        frame_keys.append(keys[-1])
    frames = []
    for k in frame_keys:
        f = go.Figure(go.Scatter(
            x=xs, y=np.clip(sums[k], -1e6, 1e6), mode="lines",
            name=f"S_{k}(x)", line=dict(color="#1f77b4")))
        f.update_layout(title=f"Частичная сумма S_{k}(x)",
                        xaxis_title="x", yaxis_title="S_n(x)",
                        template="plotly_white")
        png = f.to_image(format="png", width=700, height=450)
        frames.append(Image.open(io.BytesIO(png)).convert("RGB"))
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=duration_ms, loop=0)
        return True
    return False
