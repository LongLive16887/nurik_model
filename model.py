"""
Загрузка модели wav2vec2 и предсказание эмоций по аудиоданным.
"""
import numpy as np
import torch
import librosa
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

MODEL_NAME = "Aniemore/wav2vec2-xlsr-53-russian-emotion-recognition"
TARGET_SR = 16000

# Перевод меток эмоций на русский (модель обучена на RESD — русские диалоги)
EMOTION_RU = {
    "anger":       "Злость",
    "disgust":     "Отвращение",
    "enthusiasm":  "Энтузиазм",
    "fear":        "Страх",
    "happiness":   "Радость",
    "neutral":     "Нейтральность",
    "sadness":     "Грусть",
    # запасные варианты написания
    "angry":       "Злость",
    "happy":       "Радость",
    "sad":         "Грусть",
}

_feature_extractor = None
_model = None
_device = None


def _get_device() -> torch.device:
    """Выбирает лучшее доступное устройство: MPS → CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model():
    global _feature_extractor, _model, _device
    if _model is None:
        _device = _get_device()
        print(f"[model] Устройство: {_device}")
        print(f"[model] Загрузка модели {MODEL_NAME} ...")
        _feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        _model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
        try:
            _model = _model.to(_device)
            print(f"[model] Модель загружена на {_device}.")
        except Exception as e:
            # MPS иногда не поддерживает конкретные операции — откатываемся на CPU
            print(f"[model] Не удалось перенести на {_device}: {e}. Использую CPU.")
            _device = torch.device("cpu")
            _model = _model.to(_device)


def predict_emotion(audio: np.ndarray, sr: int) -> dict[str, float]:
    """
    Принимает аудио (float32, mono) и частоту дискретизации.
    Возвращает словарь {метка_ru: вероятность} для всех эмоций.
    """
    _load_model()

    # Ресемплирование до 16 кГц при необходимости
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

    inputs = _feature_extractor(
        audio,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
    )

    # Переносим тензоры на то же устройство, что и модель
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = _model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu()

    id2label = _model.config.id2label
    results: dict[str, float] = {}
    for idx, prob in enumerate(probs):
        label_en = id2label[idx].lower()
        label_ru = EMOTION_RU.get(label_en, label_en)
        results[label_ru] = float(prob)

    return results


def top_emotion(predictions: dict[str, float]) -> str:
    """Возвращает название эмоции с наибольшей вероятностью."""
    return max(predictions, key=predictions.get)
