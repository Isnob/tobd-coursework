"""Визуализация результатов заблаговременного планирования (advance) по 28 зонам."""
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tobd-mpl")
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "advance"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def run():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    pm = pd.read_csv(R / "planning_metrics.csv")
    pw = pd.read_csv(R / "paired_weather_effect.csv")
    fm = pd.read_csv(R / "forecast_metrics.csv")

    # 1. Тепловая карта всех 28 зон и 12 методов (window=72ч, подготовка=24ч)
    sub = pm[(pm.window_hours == 72) & (pm.min_lead_hours == 24)].copy()
    cols = [
        "Полугодовое",
        "Квартальное",
        "Неделя назад",
        "Среднее 4 недель",
        "Среднее 7 дней",
        "Погодный индекс",
        "Регрессия без погоды",
        "Лес без погоды",
        "Бустинг без погоды",
        "Регрессия + погода",
        "Лес + погода",
        "Бустинг + погода",
    ]
    piv = sub.pivot(index="zone", columns="method", values="saving_vs_annual_pct")[cols]
    fig, ax = plt.subplots(figsize=(15, 12))
    im = ax.imshow(piv.clip(-25, 45), aspect="auto", cmap="RdYlGn", vmin=-25, vmax=45)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=9)
    for i in range(len(piv.index)):
        for j in range(len(cols)):
            val = piv.iloc[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.5)
    ax.set_title(
        "Экономия относительно годового расписания, % (тест 2026 г., подготовка 24 ч, дедлайн 72 ч)\n"
        "26 европейских зон и 2 ценовые зоны России",
        fontsize=12,
    )
    fig.colorbar(im, ax=ax, shrink=0.75, label="Экономия к годовому расписанию, %")
    fig.tight_layout()
    for out_dir in (R, FIG):
        fig.savefig(out_dir / "advance_heatmap.png", dpi=160)
    plt.close(fig)

    # 2. Влияние горизонта прогноза и ширины окна дедлайна
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fm_test = fm[(fm.period == "test") & (fm.zone == "DE-LU")]
    for label, style, color in [
        ("Регрессия без погоды", "--", "#6c757d"),
        ("Регрессия + погода", "-", "#1f77b4"),
        ("Бустинг без погоды", "--", "#d95f02"),
        ("Бустинг + погода", "-", "#2ca02c"),
    ]:
        g = fm_test[fm_test.method == label].sort_values("horizon_days")
        axes[0].plot(
            g.horizon_days,
            g.MAE,
            linestyle=style,
            marker="o",
            color=color,
            label=label,
        )
    axes[0].set_xlabel("Горизонт прогноза, суток вперёд")
    axes[0].set_ylabel("MAE цены (DE-LU), евро/МВт·ч")
    axes[0].set_title("а) Ошибка прогноза по горизонту (Германия)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    span_df = pm[(pm.zone == "DE-LU") & (pm.min_lead_hours == 24)].copy()
    span_df["flex_days"] = (span_df.window_hours - span_df.min_lead_hours) // 24
    for label, style, color in [
        ("Квартальное", ":", "#7f7f7f"),
        ("Среднее 7 дней", "--", "#9467bd"),
        ("Среднее 4 недель", "-.", "#ff7f0e"),
        ("Бустинг без погоды", "--", "#1f77b4"),
        ("Бустинг + погода", "-", "#2ca02c"),
    ]:
        g = span_df[span_df.method == label].sort_values("flex_days")
        axes[1].plot(
            g.flex_days,
            g.saving_vs_annual_pct,
            linestyle=style,
            marker="o",
            color=color,
            label=label,
        )
    axes[1].set_xlabel("Допустимое окно выбора после подготовки, суток")
    axes[1].set_ylabel("Экономия к годовому расписанию, %")
    axes[1].set_title("б) Экономия при расширении дедлайна (DE-LU, подг. 24 ч)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    for out_dir in (R, FIG):
        fig.savefig(out_dir / "advance_horizons.png", dpi=160)
    plt.close(fig)

    # 3. Парный вклад погодных прогнозов по 28 зонам (Бустинг + погода против Бустинга без погоды)
    w_sub = pw[
        (pw.window_hours == 72) & (pw.min_lead_hours == 24) & (pw.model == "Бустинг")
    ].sort_values("weather_gain_pct")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in w_sub.weather_gain_pct]
    ax.barh(w_sub.zone, w_sub.weather_gain_pct, color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlabel("Снижение затрат от добавления прогноза погоды в бустинг, %")
    ax.set_title(
        "Парный вклад прогноза погоды (подготовка 24 ч, дедлайн 72 ч, тест 2026 г.)\n"
        "Одинаковые обучающие и проверочные даты в каждой зоне",
        fontsize=11,
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    for out_dir in (R, FIG):
        fig.savefig(out_dir / "advance_weather_gain.png", dpi=160)
    plt.close(fig)
    print("Saved advance figures")


if __name__ == "__main__":
    run()
