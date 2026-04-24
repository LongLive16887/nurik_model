"""
Визуализация акустических признаков и результатов классификации.
Все функции возвращают объект matplotlib.figure.Figure.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import librosa
import librosa.display

# Использование бэкенда без отображения окна (для Gradio)
matplotlib.use("Agg")

# Цветовая карта спектрограмм
CMAP_SPEC = "magma"
CMAP_CHROMA = "coolwarm"

# Цвета для столбчатой диаграммы эмоций
EMOTION_COLORS = [
    "#e74c3c", "#3498db", "#9b59b6", "#e67e22",
    "#2ecc71", "#95a5a6", "#1abc9c", "#f39c12",
]


def _base_fig(figsize=(9, 3)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.tick_params(colors="#ccccdd")
    ax.xaxis.label.set_color("#ccccdd")
    ax.yaxis.label.set_color("#ccccdd")
    ax.title.set_color("#ffffff")
    return fig, ax


def plot_waveform(audio: np.ndarray, sr: int) -> plt.Figure:
    """Осциллограмма сигнала во временной области."""
    fig, ax = _base_fig()
    times = np.linspace(0, len(audio) / sr, num=len(audio))
    ax.plot(times, audio, color="#7aa2f7", linewidth=0.6)
    ax.set_xlabel("Время (с)")
    ax.set_ylabel("Амплитуда")
    ax.set_title("Осциллограмма")
    ax.set_xlim(0, times[-1])
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(mel_db: np.ndarray, sr: int) -> plt.Figure:
    """Мел-спектрограмма (логарифмический масштаб, дБ)."""
    fig, ax = _base_fig(figsize=(9, 4))
    hop_length = 512
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax,
        cmap=CMAP_SPEC,
    )
    fig.colorbar(img, ax=ax, format="%+2.0f дБ")
    ax.set_title("Мел-спектрограмма")
    ax.set_xlabel("Время (с)")
    ax.set_ylabel("Частота (Гц)")
    fig.tight_layout()
    return fig


def plot_mfcc(mfcc: np.ndarray) -> plt.Figure:
    """Тепловая карта первых 13 MFCC-коэффициентов."""
    fig, ax = _base_fig(figsize=(9, 4))
    img = librosa.display.specshow(
        mfcc,
        x_axis="frames",
        ax=ax,
        cmap="viridis",
    )
    fig.colorbar(img, ax=ax)
    ax.set_title("MFCC-коэффициенты (первые 13)")
    ax.set_xlabel("Кадр")
    ax.set_ylabel("Коэффициент")
    # Метки оси Y: 1..N_MFCC
    n = mfcc.shape[0]
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"MFCC {i+1}" for i in range(n)], fontsize=7)
    fig.tight_layout()
    return fig


def plot_chromagram(chroma: np.ndarray, sr: int) -> plt.Figure:
    """Хромаграмма (12 полутонов)."""
    fig, ax = _base_fig(figsize=(9, 4))
    hop_length = 512
    img = librosa.display.specshow(
        chroma,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="chroma",
        ax=ax,
        cmap=CMAP_CHROMA,
    )
    fig.colorbar(img, ax=ax)
    ax.set_title("Хромаграмма")
    ax.set_xlabel("Время (с)")
    ax.set_ylabel("Высота тона")
    fig.tight_layout()
    return fig


def plot_emotion_bars(predictions: dict[str, float]) -> plt.Figure:
    """Горизонтальная столбчатая диаграмма вероятностей всех эмоций."""
    labels = list(predictions.keys())
    values = [predictions[l] * 100 for l in labels]

    # Сортировка по убыванию вероятности
    pairs = sorted(zip(values, labels), reverse=True)
    values, labels = zip(*pairs)

    fig, ax = _base_fig(figsize=(7, 4))
    bars = ax.barh(
        labels,
        values,
        color=EMOTION_COLORS[: len(labels)],
        edgecolor="none",
        height=0.6,
    )

    # Подписи значений на столбцах
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            color="#ccccdd",
            fontsize=9,
        )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Вероятность (%)")
    ax.set_title("Распределение эмоций")
    ax.invert_yaxis()  # наибольшая вероятность сверху
    fig.tight_layout()
    return fig
