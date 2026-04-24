"""
Извлечение акустических признаков из аудиосигнала с помощью librosa.
"""
import numpy as np
import librosa

N_MFCC = 13       # количество MFCC-коэффициентов
N_MELS = 128      # количество мел-фильтров
HOP_LENGTH = 512  # шаг окна для STFT


def extract_features(audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """
    Извлекает MFCC, мел-спектрограмму и хромаграмму из аудиосигнала.

    Параметры:
        audio: аудиосигнал в формате float32, mono
        sr:    частота дискретизации

    Возвращает словарь:
        'mfcc'  — MFCC-коэффициенты (N_MFCC × frames)
        'mel'   — мел-спектрограмма в дБ (N_MELS × frames)
        'chroma'— хромаграмма (12 × frames)
    """
    # MFCC: первые N_MFCC коэффициентов
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        hop_length=HOP_LENGTH,
    )

    # Мел-спектрограмма в логарифмическом масштабе (дБ)
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    # Хромаграмма (12 полутонов)
    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sr,
        hop_length=HOP_LENGTH,
    )

    return {"mfcc": mfcc, "mel": mel_db, "chroma": chroma}
