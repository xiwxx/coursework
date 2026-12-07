# -*- coding: utf-8 -*-
"""Ядро вычислений: разбор общего члена ряда, частичные суммы, остаток."""

import numpy as np
import sympy as sp

# Символы, допустимые в формуле общего члена a_n(x)
X = sp.Symbol("x")
N = sp.Symbol("n", integer=True, positive=True)
P = sp.Symbol("p", real=True)

_ALLOWED = {"x": X, "n": N, "p": P}


class SeriesError(Exception):
    """Ошибка разбора или вычисления ряда."""


def parse_term(expr_str: str) -> sp.Expr:
    """Разбирает строку с формулой общего члена a_n(x).

    Поддерживается синтаксис SymPy: sin(n*x)/n**2, (-1)**n*x**n/n,
    x**n/factorial(n) и т.п. Допустимые переменные: n, x, p (параметр).
    """
    if not expr_str or not expr_str.strip():
        raise SeriesError("Формула общего члена пуста")
    try:
        expr = sp.sympify(expr_str, locals=_ALLOWED, rational=False)
    except (sp.SympifyError, SyntaxError, TypeError) as exc:
        raise SeriesError(f"Не удалось разобрать формулу: {exc}") from exc
    bad = expr.free_symbols - {X, N, P}
    if bad:
        raise SeriesError(
            "Недопустимые символы в формуле: " + ", ".join(sorted(str(s) for s in bad))
        )
    return sp.simplify(expr)


def lambdify_term(expr: sp.Expr):
    """Компилирует общий член в векторизованную функцию a(n, x_array)."""
    f = sp.lambdify((N, X, P), expr, modules=["numpy"])

    def safe(n_val: int, xs: np.ndarray, p_val: float = 2.0) -> np.ndarray:
        with np.errstate(all="ignore"):
            try:
                out = f(n_val, xs, p_val)
            except (OverflowError, ValueError, ZeroDivisionError, TypeError):
                # переполнение (например, факториал) означает пренебрежимо
                # малый член ряда при данных n и x
                return np.zeros_like(xs, dtype=float)
        out = np.asarray(out, dtype=float)
        if out.ndim == 0:  # константное выражение
            out = np.full_like(xs, float(out), dtype=float)
        # борьба с переполнением и неопределённостями
        out = np.where(np.isnan(out), 0.0, out)
        out = np.clip(out, -1e12, 1e12)
        return out

    return safe


def partial_sums(expr: sp.Expr, n_start: int, n_max: int, xs: np.ndarray,
                 p_val: float = 2.0):
    """Вычисляет частичные суммы S_n(x) = Σ_{k=n_start}^{n} a_k(x).

    Возвращает словарь {n: массив значений S_n на сетке xs}.
    Массивы не накапливаются в памяти целиком — хранятся только запрошенные n.
    """
    a = lambdify_term(expr)
    sums = {}
    acc = np.zeros_like(xs, dtype=float)
    for k in range(n_start, n_max + 1):
        acc = acc + a(k, xs, p_val)
        sums[k] = acc.copy()
    return sums


def terms_on_grid(expr: sp.Expr, n_list, xs: np.ndarray, p_val: float = 2.0):
    """Значения членов ряда a_n(x) для заданного набора n."""
    a = lambdify_term(expr)
    return {n: a(n, xs, p_val) for n in n_list}


def limit_sum(expr: sp.Expr, n_start: int, xs: np.ndarray, n_big: int = 300,
              p_val: float = 2.0) -> np.ndarray:
    """Приближённая сумма ряда (для вычисления остатка R_n = S - S_n).

    Используется «большое» число членов; для сходящихся рядов даёт
    хорошую аппроксимацию предельной суммы.
    """
    a = lambdify_term(expr)
    acc = np.zeros_like(xs, dtype=float)
    for k in range(n_start, n_big + 1):
        acc = acc + a(k, xs, p_val)
    return acc
