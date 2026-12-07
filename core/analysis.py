# -*- coding: utf-8 -*-
"""Анализ сходимости: признаки, радиус сходимости, равномерная сходимость."""

import numpy as np
import sympy as sp

from .series_core import X, N, P, SeriesError, lambdify_term


def detect_power_series(expr: sp.Expr):
    """Определяет, является ли ряд степенным: a_n(x) = c_n * x^n.

    Возвращает (True, c_n) либо (False, None).
    """
    try:
        c = sp.simplify(expr / X ** N)
    except (ZeroDivisionError, sp.PoleError, NotImplementedError):
        return False, None
    if X in c.free_symbols:
        return False, None
    return True, sp.simplify(c)


def radius_of_convergence(c_n: sp.Expr):
    """Радиус сходимости степенного ряда по формуле Коши–Адамара.

    R = 1 / lim sup |c_n|^(1/n); возвращает (R, описание способа).
    """
    try:
        L = sp.limit(sp.Abs(c_n) ** (sp.Rational(1, 1) / N), N, sp.oo)
    except (sp.PoleError, NotImplementedError, ValueError):
        # запасной путь — численная оценка корня по последовательности
        try:
            vals = [abs(complex(sp.N(c_n.subs(N, k)))) ** (1.0 / k)
                    for k in range(2, 40)]
            vals = [v for v in vals if np.isfinite(v)]
            if not vals:
                return None, "численная оценка не удалась"
            L = sp.Float(np.median(vals[-10:]))
            return (1.0 / float(L) if float(L) > 0 else sp.oo), \
                   "численная оценка корня |c_n|^(1/n)"
        except Exception:
            return None, "радиус не определён"
    if L == 0:
        return sp.oo, "lim |c_n|^(1/n) = 0 (признак Коши)"
    if L == sp.oo:
        return sp.Integer(0), "lim |c_n|^(1/n) = ∞"
    return 1 / L, "lim |c_n|^(1/n) = " + sp.sstr(L)


def ratio_limits(expr: sp.Expr, xs: np.ndarray, p_val: float = 2.0):
    """Признак Д’Аламбера: q(x) = lim |a_(n+1)/a_n| в точках сетки (численно)."""
    a = lambdify_term(expr)
    q = []
    for x0 in xs:
        num = abs(a(60, np.array([x0]), p_val)[0])
        den = abs(a(59, np.array([x0]), p_val)[0])
        if den > 1e-300 and np.isfinite(num) and np.isfinite(den):
            q.append(num / den)
        else:
            q.append(np.nan)
    return np.array(q)


def sup_norm(ys: np.ndarray) -> float:
    """sup |f(x)| на сетке."""
    v = np.nanmax(np.abs(ys)) if ys.size else 0.0
    return float(v)


def uniform_convergence(expr: sp.Expr, n_start: int, xs: np.ndarray,
                        n_list, p_val: float = 2.0):
    """Численная проверка равномерной сходимости на отрезке.

    Считает M_n = sup_x |R_n(x)|, где R_n = S_big − S_n, и проверяет,
    стремится ли M_n к нулю при n → ∞.
    """
    from .series_core import limit_sum
    S = limit_sum(expr, n_start, xs, p_val=p_val)
    mn = []
    a = lambdify_term(expr)
    acc = np.zeros_like(xs)
    for k in range(n_start, max(n_list) + 1):
        acc = acc + a(k, xs, p_val)
        if k in n_list:
            mn.append((k, sup_norm(S - acc)))
    return mn


def weierstrass_majorants(expr: sp.Expr, xs: np.ndarray, n_max: int,
                          p_val: float = 2.0):
    """Мажоранта Вейерштрасса: M_n = sup_x |a_n(x)| и частичная сумма Σ M_k."""
    a = lambdify_term(expr)
    M = [sup_norm(a(k, xs, p_val)) for k in range(1, n_max + 1)]
    M = np.array(M)
    cum = np.cumsum(M)
    # устойчивость суммы: относительный прирост на последних 25 %
    tail = max(1, n_max // 4)
    rel_growth = (cum[-1] - cum[-1 - tail]) / (abs(cum[-1]) + 1e-300)
    converges = rel_growth < 1e-3
    return M, cum, converges, rel_growth


def alternating_bound(expr: sp.Expr, xs: np.ndarray, n_last: int,
                      p_val: float = 2.0):
    """Оценка остатка знакочередующегося ряда: |R_n| <= |a_(n+1)|."""
    a = lambdify_term(expr)
    return sup_norm(a(n_last + 1, xs, p_val))


def numeric_analysis(expr: sp.Expr, n_start: int, xs: np.ndarray,
                     n_display, p_val: float = 2.0):
    """Сводный численный анализ ряда — возвращает словарь результатов."""
    res = {}
    is_power, c_n = detect_power_series(expr)
    res["is_power"] = is_power
    if is_power:
        R, how = radius_of_convergence(c_n)
        res["radius"] = R
        res["radius_how"] = how
        res["c_n"] = c_n
    # признак Д’Аламбера в точках сетки
    q = ratio_limits(expr, xs, p_val)
    res["q_median"] = float(np.nanmedian(q)) if np.isfinite(q).any() else None
    # мажоранты Вейерштрасса
    n_max = max(60, max(n_display))
    M, cum, conv, growth = weierstrass_majorants(expr, xs, n_max, p_val)
    res["M_n"] = M
    res["M_sum"] = float(cum[-1])
    res["M_converges"] = bool(conv)
    res["M_growth"] = float(growth)
    # равномерная сходимость по поведению sup |R_n|
    n_list_u = sorted(set([max(n_display), 30, 60, 90, 120] + list(n_display)))
    mn = uniform_convergence(expr, n_start, xs, [n for n in n_list_u if n <= 200],
                             p_val)
    res["remainder_sup"] = mn
    first, last = mn[0], mn[-1]
    res["uniform_trend"] = (last[1] < first[1] * 0.2 and last[1] < 0.05)
    return res
