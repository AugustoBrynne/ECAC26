"""Pipeline da aplicação: transforma uma música numa linha de números e prevê o quadrante.

As mesmas funções são usadas pelo notebook (secção 10) e pela página (secção 16),
por isso o notebook e a aplicação calculam exatamente as mesmas colunas.

predict(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict
    metadata: uma linha de metadata.csv, em texto (sem Quadrant).
    audio_path, lyrics_path, cover_path: ficheiros da música, ou None se faltarem.

O modelo (model.joblib) é ajustado e exportado pelo notebook (secções 14 e 16).
`python student_pipeline.py` volta a ajustá-lo com as mesmas músicas de treino.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction import FeatureHasher

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
NAN = float("nan")

_HERE = Path(__file__).resolve().parent
_DATASET = _HERE.parent / "dataset"
_TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
_MEDIA = _DATASET / "dataset"
METADATA_CSV = _TABLES / "metadata.csv"
TEST_CSV = _TABLES / "test_songs.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = _HERE / "model.joblib"
TRAIN_FEATURES_CSV = _HERE / "train_features.csv"
_CACHE_DIR = _HERE / "cache"

# Nomes das colunas de cada função (as mesmas para todas as músicas).
AUDIO_KEYS = ["a_mfcc_mean", "a_mfcc_std", "a_chroma_mean", "a_chroma_std", "a_tempo", "a_onset_mean",
              "a_rms_mean", "a_zcr", "a_centroid", "a_bandwidth", "a_rolloff", "a_flatness", "a_flux"]
LYRIC_KEYS = ["l_words", "l_unique_ratio", "l_mean_word_length", "l_mean_line_words", "l_repetition",
              "l_exclamation", "l_question", "l_upper_ratio", "l_verse_count", "l_punctuation",
              "l_positive_lexicon", "l_negative_lexicon"]
COVER_KEYS = ["c_rgb_0_mean", "c_rgb_1_mean", "c_rgb_2_mean", "c_rgb_0_std", "c_rgb_1_std", "c_rgb_2_std",
              "c_brightness", "c_contrast", "c_entropy", "c_edge_density", "c_center_brightness",
              "c_border_brightness"]
PANNS_KEYS = [f"panns_{i:04d}" for i in range(2048)]   # vetor do áudio (CNN14)
SBERT_KEYS = [f"sbert_{i:03d}" for i in range(384)]    # vetor da letra (MiniLM)
RESNET_KEYS = [f"resnet_{i:04d}" for i in range(2048)]  # vetor da capa (ResNet-50)
TAG_HASH_SIZE = 32

POSITIVE_WORDS = {"love", "happy", "joy", "good", "light"}
NEGATIVE_WORDS = {"hate", "sad", "pain", "dark", "alone"}


def _all_nan(keys):
    return {key: NAN for key in keys}


# ---------------------------------------------------------------- metadados

def _number(value) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return NAN


def _year(value) -> float:
    match = re.search(r"\d{4}", str(value or ""))
    return float(match.group(0)) if match else NAN


def _duration_seconds(value) -> float:
    """Mesmas regras da limpeza (secção 4.3): inválidos passam a NaN, unidades erradas são convertidas."""
    duration = _number(value)
    if duration <= 0 or duration == 9999:
        return NAN
    if duration > 10000:      # estava em milissegundos
        return duration / 1000
    if duration < 10:         # estava em minutos
        return duration * 60
    return duration


def _hashed_tags(value, name: str) -> dict:
    """Etiquetas separadas por vírgulas -> 32 colunas (hashing, sem vocabulário ajustado)."""
    tags = [tag.strip() for tag in str(value or "").split(",") if tag.strip()]
    keys = [f"m_{name}_hash_{i}" for i in range(TAG_HASH_SIZE)]
    if not tags:
        return _all_nan(keys)
    hasher = FeatureHasher(n_features=TAG_HASH_SIZE, input_type="string", alternate_sign=False)
    counts = hasher.transform([tags]).toarray()[0]
    return dict(zip(keys, counts.astype(float)))


def metadata_features(metadata: dict | None) -> dict:
    """Duração, ano, relevância (com indicadores de falta) e etiquetas de género e estilo.

    Moods e Themes não são usados: as etiquetas de humor definiram o quadrante (fuga do alvo).
    """
    metadata = metadata or {}
    duration = _duration_seconds(metadata.get("Duration"))

    year = _number(metadata.get("ActualYear"))
    if np.isnan(year):                       # quem escreve à mão só preenche Year
        year = _year(metadata.get("Year"))
    if not 0 < year <= 2026 or year < _year(metadata.get("LowestYear")):
        year = NAN

    relevance = _number(metadata.get("Relevance"))
    if not relevance > 0:
        relevance = NAN

    row = {
        "m_duration": duration,
        "m_duration_missing": float(np.isnan(duration)),
        "m_year": year,
        "m_year_missing": float(np.isnan(year)),
        "m_relevance": relevance,
        "m_relevance_missing": float(np.isnan(relevance)),
    }
    row.update(_hashed_tags(metadata.get("Genres"), "genres"))
    row.update(_hashed_tags(metadata.get("Styles"), "styles"))
    return row


# ------------------------------------------------------ modelos pré-treinados

_MODELS = {}


def _models() -> dict:
    """Carrega os três modelos fornecidos uma única vez."""
    if not _MODELS:
        from ecac_extractors import AudioEmbedder, CoverEmbedder, LyricsEmbedder
        _MODELS["audio"] = AudioEmbedder()
        _MODELS["lyrics"] = LyricsEmbedder()
        _MODELS["cover"] = CoverEmbedder()
    return _MODELS


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vetor deste ficheiro, calculado uma vez e guardado em cache/ (pelo conteúdo do ficheiro)."""
    path = Path(path)
    digest = hashlib.sha256(cache_name.encode("utf-8") + b"\0" + path.read_bytes()).hexdigest()
    folder = _CACHE_DIR / cache_name
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=float).reshape(-1)
    np.save(stored, vector)
    return vector


# ------------------------------------------------------------------- áudio

def _audio_descriptors(path) -> dict:
    """13 descritores dos primeiros 30 s: harmonia (chroma), ritmo (tempo, onsets),
    dinâmica (RMS), timbre (MFCC, espectro) e textura (ZCR, flatness, flux)."""
    import subprocess
    import imageio_ffmpeg
    import librosa

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-v", "error", "-i", str(path), "-t", "30", "-ac", "1", "-ar", "22050", "-f", "f32le", "pipe:1"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    y = np.frombuffer(raw, dtype="<f4")
    if len(y) == 0:
        raise ValueError(f"Áudio vazio: {path}")

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mfcc=13, n_fft=2048, hop_length=512)
    chroma = librosa.feature.chroma_stft(y=y, sr=22050, n_fft=2048, hop_length=512)
    onset = librosa.onset.onset_strength(y=y, sr=22050)
    tempo = librosa.feature.tempo(onset_envelope=onset, sr=22050)
    return {
        "a_mfcc_mean": float(mfcc.mean()), "a_mfcc_std": float(mfcc.std()),
        "a_chroma_mean": float(chroma.mean()), "a_chroma_std": float(chroma.std()),
        "a_tempo": float(tempo[0]), "a_onset_mean": float(onset.mean()),
        "a_rms_mean": float(librosa.feature.rms(y=y).mean()),
        "a_zcr": float(librosa.feature.zero_crossing_rate(y).mean()),
        "a_centroid": float(librosa.feature.spectral_centroid(S=S, sr=22050).mean()),
        "a_bandwidth": float(librosa.feature.spectral_bandwidth(S=S, sr=22050).mean()),
        "a_rolloff": float(librosa.feature.spectral_rolloff(S=S, sr=22050).mean()),
        "a_flatness": float(librosa.feature.spectral_flatness(S=S).mean()),
        "a_flux": float(np.diff(S, axis=1).clip(0).mean()),
    }


def audio_features(audio_path=None) -> dict:
    """Descritores do áudio + vetor do CNN14. Sem ficheiro (ou ilegível): tudo NaN."""
    row = _all_nan(AUDIO_KEYS + PANNS_KEYS)
    if audio_path is None:
        return row
    try:
        row.update(_audio_descriptors(audio_path))
        vector = cached_vector(audio_path, lambda p: _models()["audio"](p), "panns_cnn14")
        row.update(zip(PANNS_KEYS, vector))
    except Exception as error:  # um ficheiro estragado não deve parar tudo
        print(f"Áudio ignorado ({audio_path}): {error}")
    return row


# ------------------------------------------------------------------- letras

def _lyric_descriptors(text: str) -> dict:
    """12 descritores: conteúdo (léxico), estilo (palavras, pontuação) e estrutura (versos, repetição)."""
    words = re.findall(r"\b[\w']+\b", text.lower())
    distinct = len(set(words))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)
    return {
        "l_words": len(words),
        "l_unique_ratio": distinct / n_words,
        "l_mean_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "l_mean_line_words": float(np.mean([len(line.split()) for line in lines])) if lines else 0.0,
        "l_repetition": 1 - distinct / n_words,
        "l_exclamation": text.count("!"),
        "l_question": text.count("?"),
        "l_upper_ratio": sum(c.isupper() for c in text) / n_chars,
        "l_verse_count": len(lines),
        "l_punctuation": sum(c in "!?.,;:" for c in text) / n_chars,
        "l_positive_lexicon": sum(w in POSITIVE_WORDS for w in words),
        "l_negative_lexicon": sum(w in NEGATIVE_WORDS for w in words),
    }


def lyric_features(lyrics_path=None) -> dict:
    """Descritores da letra + vetor do MiniLM. Sem ficheiro: tudo NaN."""
    row = _all_nan(LYRIC_KEYS + SBERT_KEYS)
    if lyrics_path is None:
        return row
    try:
        text = Path(lyrics_path).read_text(encoding="utf-8", errors="replace")
        row.update(_lyric_descriptors(text))
        vector = cached_vector(lyrics_path, lambda p: _models()["lyrics"](Path(p)), "minilm_l6_v2")
        row.update(zip(SBERT_KEYS, vector))
    except Exception as error:
        print(f"Letra ignorada ({lyrics_path}): {error}")
    return row


# -------------------------------------------------------------------- capa

def _cover_descriptors(path) -> dict:
    """12 descritores: cor (RGB, brilho), textura (contraste, entropia, arestas) e composição (centro/bordo)."""
    from PIL import Image
    from scipy.stats import entropy

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    gray = pixels.mean(axis=2)
    edges = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()
    histogram = np.histogram(gray, bins=16, range=(0, 1), density=True)[0]
    border = np.concatenate([gray[:28].ravel(), gray[-28:].ravel(), gray[:, :28].ravel(), gray[:, -28:].ravel()])
    return {
        "c_rgb_0_mean": float(pixels[:, :, 0].mean()), "c_rgb_1_mean": float(pixels[:, :, 1].mean()),
        "c_rgb_2_mean": float(pixels[:, :, 2].mean()), "c_rgb_0_std": float(pixels[:, :, 0].std()),
        "c_rgb_1_std": float(pixels[:, :, 1].std()), "c_rgb_2_std": float(pixels[:, :, 2].std()),
        "c_brightness": float(gray.mean()), "c_contrast": float(gray.std()),
        "c_entropy": float(entropy(histogram + 1e-12)), "c_edge_density": float(edges),
        "c_center_brightness": float(gray[56:168, 56:168].mean()),
        "c_border_brightness": float(border.mean()),
    }


def cover_features(cover_path=None) -> dict:
    """Descritores da capa + vetor do ResNet-50. Sem capa (é opcional): tudo NaN."""
    row = _all_nan(COVER_KEYS + RESNET_KEYS)
    if cover_path is None:
        return row
    try:
        row.update(_cover_descriptors(cover_path))
        vector = cached_vector(cover_path, lambda p: _models()["cover"](p), "resnet50_imagenet1k_v2")
        row.update(zip(RESNET_KEYS, vector))
    except Exception as error:
        print(f"Capa ignorada ({cover_path}): {error}")
    return row


# ------------------------------------------------------------ juntar tudo

def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """Uma música -> um dicionário com todas as colunas."""
    row = {}
    row.update(metadata_features(metadata))
    row.update(audio_features(audio_path))
    row.update(lyric_features(lyrics_path))
    row.update(cover_features(cover_path))
    return row


def make_pipeline():
    """O pipeline escolhido no notebook (secções 12 a 14), ainda por ajustar."""
    return clone(joblib.load(MODEL_PATH)["pipeline"])


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Volta a ajustar o pipeline com as músicas de treino exportadas pelo notebook.

    train_features.csv tem uma linha por música de treino (as de teste nunca lá estão)
    e a coluna Quadrant. Os outros argumentos ficam por compatibilidade com a página.
    """
    model_path = Path(model_path or MODEL_PATH)
    table = pd.read_csv(TRAIN_FEATURES_CSV, float_precision="round_trip")
    y = table.pop("Quadrant").to_numpy()
    columns = list(table.columns)
    pipeline = make_pipeline()
    pipeline.fit(table.to_numpy(dtype=float), y)
    joblib.dump({"pipeline": pipeline, "columns": columns}, model_path)
    return model_path


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Calcula as colunas da música e devolve o quadrante, as probabilidades e a confiança."""
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(f"Não há modelo em {model_path}. Corra a secção 16 do notebook.")
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    columns = list(bundle["columns"])

    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    vector = np.array([[row.get(name, NAN) for name in columns]], dtype=float)

    quadrant = str(pipeline.predict(vector)[0])
    probabilities = {name: 0.0 for name in QUADRANTS}
    for name, probability in zip(pipeline.classes_, pipeline.predict_proba(vector)[0]):
        probabilities[str(name)] = float(probability)
    # Confiança: peso dos vizinhos que votam no quadrante previsto (não é uma probabilidade calibrada).
    return {"quadrant": quadrant, "probabilities": probabilities, "confidence": round(probabilities[quadrant], 2)}


# ----------------------------------------------- funções usadas pelo notebook

def find_media(folder: Path, song_id, suffix: str) -> Path | None:
    """Ficheiro desta música em Q1..Q4, ou None. Só se usa o nome do ficheiro, nunca a pasta."""
    song_id = str(song_id or "").strip()
    for quadrant in QUADRANTS:
        path = folder / quadrant / f"{song_id}{suffix}"
        if song_id and path.is_file():
            return path
    return None


def song_metadata(record: dict | None) -> dict:
    """Uma linha de metadata.csv como a página a envia: sem Quadrant e sem células vazias."""
    sent = {}
    for key, value in (record or {}).items():
        text = "" if value is None else str(value)
        if key != "Quadrant" and text.strip() != "":
            sent[str(key)] = text
    return sent


if __name__ == "__main__":
    # Importar o próprio módulo para o pipeline ficar guardado como student_pipeline.X.
    import student_pipeline

    print(f"wrote {student_pipeline.train()}")
