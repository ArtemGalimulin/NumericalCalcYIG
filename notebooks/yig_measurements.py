"""Чтение измерений ЖИГ и прослеживание минимумов B1–B5 по данным."""

import ctypes
from ctypes.util import find_library
import pickle
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import theilslopes


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARCHIVE = "YIG S21(H,T) main.rar"
ARCHIVE_PARTS = tuple(f"{ARCHIVE}.part{i:02d}" for i in range(1, 6))
FROZEN_BACKGROUND = (3771., 3866.)
COLD_TRAIN = "s21(H)_0.02K.pickle"
COLD_TEST = "s21(H)_0.03K.pickle"
OLD = "FMR_YIG_students1.pickle"


class ArrayUnpickler(pickle.Unpickler):
    """Читать только измерительные структуры из массивов и скаляров NumPy."""

    def find_class(self, module, name):
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)
        raise pickle.UnpicklingError((module, name))


def read_pickle(path):
    """Загрузить исходный файл VNA."""
    with path.open("rb") as stream:
        return ArrayUnpickler(stream).load()


def dips(frequency, amplitude, prominence, distance, width):
    """Вернуть частоту минимума, выраженность и ширину на её половине."""
    step = np.median(np.diff(frequency))
    indices, props = find_peaks(-amplitude, prominence=prominence, distance=distance / step,
                               width=width / step)
    left, middle, right = amplitude[indices - 1], amplitude[indices], amplitude[indices + 1]
    center = frequency[indices] + .5 * step * (left - right) / (left - 2*middle + right)
    return np.column_stack((center, props["prominences"], props["widths"] * step))


def load_run(path):
    """Сохранить реальную частотную сетку, комплексный отклик и нормированный модуль."""
    raw = read_pickle(path)
    if "sdata" in raw:
        field = np.asarray(raw["feild"])
        frequency = np.asarray(raw["frequencies"]) / 1e6
        s21 = np.asarray(raw["sdata"])
        temperature = np.asarray(raw["T_real"])
        current = np.asarray(raw["I_magnet"])
        background = np.interp(frequency, np.asarray(raw["frequencies_ref"]) / 1e6, raw["S_ampl_dB_ref"])
        stamp = raw["date"]
    else:
        field = np.asarray(raw["field_array"])
        s21 = np.asarray(raw["S21_array"])
        vna = raw["VNA_parameters"]
        frequency = np.broadcast_to(np.linspace(*vna["freq_limits"], vna["nop"])/1e6, s21.shape)
        temperature = np.full(field.shape, .016)
        current = np.full(field.shape, np.nan)
        background = 20 * np.log10(abs(s21[np.flatnonzero(field == 0).item()]))
        stamp = ""
    if (frequency.shape != s21.shape or len(field) != len(s21)
            or not np.isfinite(s21).all() or np.any(s21 == 0)
            or not np.all(np.diff(frequency, axis=1) > 0) or not np.all(np.diff(field) > 0)):
        raise ValueError(f"Некорректная сетка или спектр {path.name}")
    return dict(name=path.name, stamp=stamp, field=field, current=current, temperature=temperature,
                frequency=frequency, s21=s21, normalized=20*np.log10(abs(s21)) - background)


def first_line(field, candidates):
    """Связать основную ветвь через независимую робастную оценку её наклона."""
    strongest = np.array([points[np.argmax(points[:, 1]), 0] if points.size else np.nan
                         for points in candidates])
    seed = (field >= 3350) & (field <= 4900) & np.isfinite(strongest)
    slope, _, _, _ = theilslopes(strongest[seed], field[seed])
    intercept = np.median(strongest[seed] - slope * (field[seed] - 4000))
    if not 1.8 < slope < 2.8:
        raise ValueError("Основная движущаяся ветвь не прослеживается")
    track = np.full((len(field), 3), np.nan)
    for row, points in enumerate(candidates):
        target = intercept + slope * (field[row] - 4000)
        close = points[abs(points[:, 0] - target) < (38 if field[row] >= 3350 else 85)]
        if len(close):
            track[row] = close[np.argmax(close[:, 1])]
    return track


def sweep_candidates(run):
    """Вернуть B1, все соседние минимумы каждого среза и маску неподвижного фона."""
    field, hertz, normalized = run["field"], run["frequency"], run["normalized"]
    candidates = [dips(f, trace, .055, 9., 1.) for f, trace in zip(hertz, normalized, strict=True)]
    first = first_line(field, candidates)
    crossing = np.zeros(len(field), dtype=bool)
    neighbors = [np.empty((0, 3)) for _ in field]
    for row, ((f1, _, _), freq, trace) in enumerate(zip(first, hertz, normalized, strict=True)):
        if not np.isfinite(f1):
            continue
        crossing[row] = any(f1 - 12 <= background <= f1 + 212 for background in FROZEN_BACKGROUND)
        if crossing[row]:
            continue
        fit = (freq >= f1 - 20) & (freq <= f1 + 200)
        peaks = dips(freq[fit], trace[fit], .03, 20., 2.)
        neighbors[row] = peaks[peaks[:, 0] > f1 + 17]
    return first, neighbors, crossing


def load_survey(data_dir=DATA_DIR):
    """Прочитать спектры и проследить ветви, начиная с холодного среза при 4000 Э."""
    data_dir = Path(data_dir)
    with TemporaryDirectory(prefix="yig-spectra-") as directory:
        archive = data_dir / ARCHIVE
        if not archive.is_file():
            archive = Path(directory) / ARCHIVE
            with archive.open("wb") as target:
                for part in ARCHIVE_PARTS:
                    with (data_dir / part).open("rb") as source:
                        copyfileobj(source, target, length=1 << 20)
        extract_rar(archive, directory)
        paths = sorted(Path(directory).glob("s21(H)_*.pickle"))
        runs = {path.name: load_run(path) for path in [*paths, data_dir / OLD]}
    if not {COLD_TRAIN, COLD_TEST, OLD} <= runs.keys():
        raise ValueError("Нет двух холодных проходов и исходной серии 16 мК.")
    cold = runs[COLD_TRAIN]
    i = field_index(cold, 4000)
    first, candidates, _ = sweep_candidates(cold)
    seed = candidates[i][:4, 0] - first[i, 0]
    if seed.size != 4 or not np.isfinite(seed).all():
        raise ValueError("На холодном срезе при 4000 Э нужны четыре опорных минимума.")
    reference = seed.copy()
    temperatures = sorted((name for name in runs if name not in (OLD, COLD_TRAIN)),
                          key=lambda name: np.median(runs[name]["temperature"]))
    for name in (COLD_TRAIN, *temperatures, OLD):
        run = runs[name]
        if name == OLD:
            seed = reference
        peaks, crossing = track_group(run, seed)
        runs[name] = run | {"peaks": peaks, "crossing": crossing}
        at_reference = peaks[field_index(run, 4000), :, 0]
        offsets = at_reference[1:] - at_reference[0]
        seed = np.where(np.isfinite(offsets), offsets, seed)
    return runs


def track_group(run, seed, tolerance=12.):
    """Сопоставить B2–B5 по непрерывности отстроек с пропуском ненайденных линий."""
    first, candidates, crossing = sweep_candidates(run)
    anchor = field_index(run, 4000)
    peaks = np.full((len(first), len(seed) + 1, 3), np.nan)
    peaks[:, 0] = first

    def follow(rows, guide):
        """Переносить опорные отстройки, обновляя их только измеренными совпадениями."""
        guide = guide.copy()
        missing = np.full((len(guide), len(guide)), tolerance**2)
        for i in rows:
            available = candidates[i]
            if not len(available):
                continue
            offsets = available[:, 0] - first[i, 0]
            distance = (guide[:, None] - offsets)**2
            labels, matches = linear_sum_assignment(np.column_stack((distance, missing)))
            for label, match in zip(labels, matches, strict=True):
                if match < len(available) and distance[label, match] < tolerance**2:
                    peaks[i, label + 1] = available[match]
                    guide[label] = offsets[match]
        return guide

    at_anchor = follow((anchor,), seed)
    follow(range(anchor + 1, len(first)), at_anchor)
    follow(range(anchor - 1, -1, -1), at_anchor)
    return peaks, crossing


def field_index(run, field):
    """Найти точный измеренный срез по метке поля."""
    return np.flatnonzero(run["field"] == field).item()


def temperature_label(run):
    """Подписать проход по показаниям термометра."""
    temperature = np.median(run["temperature"])
    return f"{1000 * temperature:.1f} мК" if temperature < .1 else f"{temperature:.2g} К"


def extract_rar(source, destination):
    """Распаковать измерительные pickle-файлы в переданный каталог."""
    library = find_library("archive")
    if library is None:
        raise RuntimeError("Нужна libarchive. Можно также передать каталог уже распакованных измерений.")
    api = ctypes.CDLL(library)
    ptr, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int

    def bind(name, result, *arguments):
        function = getattr(api, name)
        function.restype = result
        function.argtypes = arguments
        return function

    create = bind("archive_read_new", ptr)
    enable = bind("archive_read_support_format_rar5", integer, ptr)
    open_file = bind("archive_read_open_filename", integer, ptr, string, ctypes.c_size_t)
    next_entry = bind("archive_read_next_header", integer, ptr, ctypes.POINTER(ptr))
    entry_name = bind("archive_entry_pathname", string, ptr)
    read_data = bind("archive_read_data", ctypes.c_ssize_t, ptr, ptr, ctypes.c_size_t)
    error_string = bind("archive_error_string", string, ptr)
    free = bind("archive_read_free", integer, ptr)
    archive = create()

    def check(code):
        if code < 0:
            raise RuntimeError(error_string(archive).decode(errors="replace"))

    try:
        check(enable(archive))
        check(open_file(archive, bytes(source), 10240))
        buffer = ctypes.create_string_buffer(1 << 20)
        entry = ptr()
        while (status := next_entry(archive, ctypes.byref(entry))) != 1:
            check(status)
            name = entry_name(entry).decode()
            if not re.fullmatch(r"s21\(H\)_\d+\.\d+K\.pickle", name):
                raise ValueError(f"Неожиданная запись в архиве {name!r}")
            with (Path(destination) / name).open("wb") as stream:
                while (amount := read_data(archive, buffer, len(buffer))) != 0:
                    check(amount)
                    stream.write(buffer.raw[:amount])
    finally:
        free(archive)
