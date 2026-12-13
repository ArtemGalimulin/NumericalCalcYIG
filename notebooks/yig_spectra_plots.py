"""Иллюстрации для обзора измеренных спектров ЖИГ."""

import matplotlib.pyplot as plt
import numpy as np

from yig_doublets import check_triplet
from yig_measurements import dips, field_index, temperature_label


def native_cut(run, field):
    """Вернуть измеренные точки относительно B1 и снять общий уровень фона."""
    row = field_index(run, field)
    first = run["peaks"][row, 0, 0]
    offset = run["frequency"][row] - first
    amplitude = run["normalized"][row].copy()
    flanks = ((offset >= -35) & (offset < -18)) | ((offset > 230) & (offset < 280))
    amplitude -= np.median(amplitude[flanks])
    return offset, amplitude


def stacked_spectra(runs, fields):
    """Выбрать общие сдвиги по температуре и показать полную глубину провалов."""
    limits = (-23, 235)
    spectra = [[native_cut(run, field) for run in runs] for field in fields]
    # Сравниваем соседние кривые на общей оси только для выбора расстояния.
    sample = np.linspace(*limits, 2601)
    amplitudes = np.array([[np.interp(sample, x, y) for x, y in panel] for panel in spectra])
    overlap = np.max(amplitudes[:, :-1] - amplitudes[:, 1:], axis=(0, 2))
    levels = np.r_[0., np.cumsum(np.maximum(.46, overlap + .13))]
    visible = [[y[(x >= limits[0]) & (x <= limits[1])] + level
                for (x, y), level in zip(panel, levels, strict=True)] for panel in spectra]
    bottom = min(y.min() for panel in visible for y in panel)
    top = max(y.max() for panel in visible for y in panel)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7), sharex=True, sharey=True, layout="constrained")
    colors = plt.cm.viridis(np.linspace(.11, .83, len(runs)))
    for field, panel, shifted, ax in zip(fields, spectra, visible, axes.flat, strict=True):
        for (offset, _), y, level, color in zip(panel, shifted, levels, colors, strict=True):
            keep = (offset >= limits[0]) & (offset <= limits[1])
            ax.axhline(level, color=".88", linewidth=.65, zorder=0)
            ax.plot(offset[keep], y, color=color, lw=.95)
        centers = runs[0]["peaks"][field_index(runs[0], field), :, 0]
        for j, center in enumerate(centers - centers[0], start=1):
            if np.isfinite(center):
                ax.axvline(center, color=".81", ls=":", lw=.75, zorder=0)
                ax.text(center, top + .14, fr"$B_{j}$", ha="center", va="center", fontsize=8)
        background = any(run["crossing"][field_index(run, field)] for run in runs)
        ax.set(title=f"{field:g} Э" + (" · фон" if background else ""), xlim=limits,
               ylim=(bottom - .10, top + .29))
    axes[0, 0].set_yticks(levels, labels=[temperature_label(run) for run in runs])
    fig.supxlabel(r"$f-f_{B_1}$, МГц")
    fig.supylabel("Температура")
    return fig


def cold_doublet(records):
    """Показать срез при 4000 Э и расщепление по полям для одного прохода."""
    fig, (ax_spectrum, ax_gap) = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    first = next(record for record in records if record.field == 4000)
    check = first.check
    window = check.one.center + np.array([-1, 1])*check.one.halfwindow
    keep = (check.frequency >= window[0]) & (check.frequency <= window[1])
    ax_spectrum.plot(check.frequency[keep] - first.first_peak, 20 * np.log10(abs(check.response[keep])),
                     "o", ms=2.7, mfc="white", mew=.7, color="C0", label="Измерение")
    dense = np.linspace(*window, 350)
    for fit, color, label in ((check.one, ".50", "Одна линия"), (check.two, "#ae3828", "Две линии")):
        ax_spectrum.plot(dense - first.first_peak, 20 * np.log10(abs(fit.predict(dense))),
                         lw=1.35, color=color, label=label)
    for frequency in check.frequencies:
        ax_spectrum.axvline(frequency - first.first_peak, lw=1, ls=":", color="#ae3828")
    ax_spectrum.set(title=r"$B_2$ при 4000 Э", xlabel=r"$f-f_{B_1}$, МГц", ylabel="Локальный модуль, дБ")
    fields = [record.field for record in records]
    gaps = [np.diff(record.check.frequencies).item() for record in records]
    ax_gap.plot(fields, gaps, "o", ms=4, mfc="white", color="C0")
    ax_gap.set(title=r"Расщепление $B_2$ по полю", xlabel="Метка поля, Э", ylabel="Разность частот, МГц")
    for ax in (ax_spectrum, ax_gap):
        ax.grid(alpha=.22)
    ax_spectrum.legend(fontsize=8, loc="best")
    return fig


def multiplet_map(records, triplets):
    """Сопоставить карты пар и троек на общих осях поля и температуры."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.8), sharex=True, sharey=True, layout="constrained")
    largest_gap = max(np.diff(r.check.frequencies).item() for r in records if r.supported)
    for j, group in enumerate((2, 3, 4)):
        upper, lower = axes[:, j]
        checked = [record for record in records if record.group == group]
        accepted = [record for record in checked if record.supported]
        upper.scatter([r.field for r in checked], [r.temperature for r in checked], s=6,
                      color=".75", alpha=.64, linewidths=0)
        image = upper.scatter([r.field for r in accepted], [r.temperature for r in accepted], s=14,
                              c=[np.diff(r.check.frequencies).item() for r in accepted],
                              cmap="viridis", vmin=1.4, vmax=largest_gap, linewidths=0)
        upper.set_title(fr"$B_{group}$")
        tested = [r for r in triplets if r.record.group == group]
        lower.scatter([r.record.field for r in tested], [r.record.temperature for r in tested],
                      s=6, color=".75", alpha=.64, linewidths=0)
        isolated = [r for r in tested if r.frequencies is not None and not r.repeated]
        lower.scatter([r.record.field for r in isolated], [r.record.temperature for r in isolated],
                      s=22, facecolors="none", edgecolors="#a85a00", linewidths=.9)
        confirmed = [r for r in tested if r.repeated]
        lower.scatter([r.record.field for r in confirmed], [r.record.temperature for r in confirmed],
                      s=30, c=[np.diff(r.frequencies).min() for r in confirmed], cmap="viridis",
                      vmin=1.4, vmax=largest_gap,
                      edgecolors=["#262626" if r.record.supported else "none" for r in confirmed],
                      linewidths=.9)
    axes[0, 0].set(yscale="log", xlim=(2950, 5050), xticks=[3000, 4000, 5000])
    axes[0, 0].set_yticks([.02, .1, .5, 2, 10], labels=["0,02", "0,1", "0,5", "2", "10"])
    axes[0, 0].set_ylabel("Дублеты\nТемпература, К")
    axes[1, 0].set_ylabel("Триплеты\nТемпература, К")
    fig.supxlabel("Метка поля, Э")
    fig.colorbar(image, ax=axes, label="Минимальный соседний интервал, МГц")
    return fig


def extra_lines(warm, intermediate, cold, repeat):
    """Показать триплет, провал между основными группами и слабый повторяемый провал."""
    fig, (triplet, middle, weak) = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")

    row = field_index(warm, 3400)
    b1 = warm["peaks"][row, 0, 0]
    f, y, two, three, frequencies, gain, spread, accepted = check_triplet(warm, row, 3)
    if not accepted:
        raise ValueError("Триплет на выбранном срезе не прошёл контроль.")
    dense = np.linspace(f.min(), f.max(), 400)
    triplet.plot(f-b1, 20*np.log10(abs(y)), ".", color="#222e45", ms=2.7, label="Данные")
    triplet.plot(dense-b1, 20*np.log10(abs(two.predict(dense))), color=".55", lw=1, label="Две линии")
    triplet.plot(dense-b1, 20*np.log10(abs(three.predict(dense))), color="#ae3828", lw=1.3, label="Три линии")
    for frequency in frequencies:
        triplet.axvline(frequency-b1, lw=1, ls=":", color="#ae3828")
    triplet.set_title(r"Триплет $B_3$ · 8 К")
    triplet.legend(title="3400 Э", fontsize=8, title_fontsize=8)

    branch_positions = []
    for j, field in enumerate((3150, 3200)):
        x, y = native_cut(intermediate, field)
        values = intermediate["peaks"][field_index(intermediate, field), :3, 0]
        _, b2, b3 = values - values[0]
        keep = (x > 20) & (x < 100)
        cut = (x > b2+10) & (x < b3-8)
        candidates = dips(x[cut], y[cut], .025, 1.5, .5)
        offset = candidates[np.argmax(candidates[:, 1]), 0]
        middle.plot(x[keep], y[keep], lw=1, color=f"C{j}", label=f"{field} Э")
        middle.scatter(offset, np.interp(offset, x, y), zorder=5, color=f"C{j}")
        branch_positions.append((b2, b3))
        for branch in (b2, b3):
            middle.axvline(branch, ls=":", lw=1, alpha=.8, color=f"C{j}", zorder=1)
    middle.set_ylim(top=middle.get_ylim()[1] + .015)
    for group, position in enumerate(np.mean(branch_positions, axis=0), start=2):
        middle.text(position, .97, fr"$B_{group}$", transform=middle.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9)
    middle.set_title(r"Между $B_2$ и $B_3$ · 4 К")
    middle.legend(fontsize=8)

    for j, (run, label) in enumerate(((cold, "Первый проход"), (repeat, "Повтор"))):
        x, y = native_cut(run, 3500)
        keep = (x > 173) & (x < 201)
        candidates = dips(x[keep], y[keep], .018, 2., .5)
        candidates = candidates[(candidates[:, 0] > 184) & (candidates[:, 0] < 192)]
        offset = candidates[np.argmax(candidates[:, 1]), 0]
        weak.plot(x[keep], y[keep], lw=1, color=f"C{j}", label=label)
        weak.scatter(offset, np.interp(offset, x, y), zorder=5, color=f"C{j}")
    weak.set_title(r"Слабый провал за $B_5$ · 20,5 мК")
    weak.legend(title="3500 Э", fontsize=8, title_fontsize=8)
    for ax in (triplet, middle, weak):
        ax.grid(alpha=.22)
    fig.supxlabel(r"$f-f_{B_1}$, МГц")
    fig.supylabel("Относительный модуль, дБ")
    return fig, frequencies-b1, gain, spread
