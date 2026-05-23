"""
Система определения эмоционального состояния в речи.
Запуск: python app.py  →  http://localhost:7860
"""
import numpy as np
import gradio as gr

from model import predict_emotion, top_emotion
from features import extract_features
from visualize import (
    plot_waveform,
    plot_mel_spectrogram,
    plot_mfcc,
    plot_chromagram,
    plot_emotion_bars,
)

# Эмодзи для каждой эмоции (отображается в заголовке результата)
EMOTION_EMOJI = {
    "Злость":       "😠",
    "Спокойствие":  "😌",
    "Отвращение":   "🤢",
    "Страх":        "😨",
    "Радость":      "😄",
    "Нейтральность":"😐",
    "Грусть":       "😢",
    "Удивление":    "😲",
}


def analyze_audio(audio):
    """
    Основной обработчик: принимает аудио от Gradio, возвращает результаты.

    audio: кортеж (sample_rate, numpy_array) от gr.Audio(type='numpy')
    """
    if audio is None:
        raise gr.Error("Загрузите аудиофайл или запишите речь с микрофона.")

    sr, data = audio

    # Нормализация в float32 [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2_147_483_648.0
    else:
        data = data.astype(np.float32)

    # Стерео → моно (усреднение каналов)
    if data.ndim == 2:
        data = data.mean(axis=1)

    if len(data) == 0:
        raise gr.Error("Аудиозапись пуста. Попробуйте снова.")

    try:
        # Распознавание эмоции моделью
        predictions = predict_emotion(data, sr)

        # Акустические признаки
        feats = extract_features(data, sr)

        # Основная эмоция
        main_emotion = top_emotion(predictions)
        emoji = EMOTION_EMOJI.get(main_emotion, "")
        main_text = f"## {emoji} {main_emotion}\n*уверенность: {predictions[main_emotion]*100:.1f}%*"

        # Графики
        bar_fig       = plot_emotion_bars(predictions)
        waveform_fig  = plot_waveform(data, sr)
        mel_fig       = plot_mel_spectrogram(feats["mel"], sr)
        mfcc_fig      = plot_mfcc(feats["mfcc"])
        chroma_fig    = plot_chromagram(feats["chroma"], sr)

        return (
            main_text,
            bar_fig,
            waveform_fig,
            mel_fig,
            mfcc_fig,
            chroma_fig,
        )

    except Exception as exc:
        raise gr.Error(f"Ошибка при анализе: {exc}") from exc


# ─── Интерфейс ────────────────────────────────────────────────────────────────

CSS = """
#title { text-align: center; }
#analyze-btn { font-size: 1.1rem; }
"""

with gr.Blocks(title="Определение эмоций в речи", css=CSS) as demo:

    gr.Markdown(
        "# Система определения эмоционального состояния в речи",
        elem_id="title",
    )
    gr.Markdown(
        "Загрузите аудиозапись или запишите речь с микрофона для анализа "
        "эмоционального состояния на основе акустических признаков."
    )

    # ── Ввод аудио ──────────────────────────────────────────────────────────
    audio_input = gr.Audio(
        label="Аудиозапись (.wav / .mp3 или микрофон)",
        sources=["upload", "microphone"],
        type="numpy",
    )

    analyze_btn = gr.Button(
        "🔍 Анализировать",
        variant="primary",
        elem_id="analyze-btn",
    )

    # ── Результаты ──────────────────────────────────────────────────────────
    with gr.Row():

        # Левая колонка: результат классификации
        with gr.Column(scale=1):
            gr.Markdown("### Результат анализа")

            main_emotion_md = gr.Markdown(
                value="*Загрузите аудио и нажмите «Анализировать»*"
            )

            emotion_chart = gr.Plot(
                label="Столбчатая диаграмма эмоций",
                show_label=True,
            )

        # Правая колонка: акустические признаки
        with gr.Column(scale=1):
            gr.Markdown("### Акустические признаки")

            with gr.Tabs():
                with gr.TabItem("🌊 Осциллограмма"):
                    waveform_plot = gr.Plot()

                with gr.TabItem("🎨 Мел-спектрограмма"):
                    mel_plot = gr.Plot()

                with gr.TabItem("📊 MFCC"):
                    mfcc_plot = gr.Plot()

                with gr.TabItem("🎵 Хромаграмма"):
                    chroma_plot = gr.Plot()

    # ── Привязка обработчика ─────────────────────────────────────────────────
    analyze_btn.click(
        fn=analyze_audio,
        inputs=[audio_input],
        outputs=[
            main_emotion_md,
            emotion_chart,
            waveform_plot,
            mel_plot,
            mfcc_plot,
            chroma_plot,
        ],
    )

if __name__ == "__main__":
    # server_name="0.0.0.0" — Gradio биндится на все интерфейсы, что решает
    # проблему "localhost not accessible" на macOS с нестандартными сетевыми настройками
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
