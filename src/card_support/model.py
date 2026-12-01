"""TF-IDF intent model with a single temperature parameter for calibration."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from card_support.routing import Prediction

MODEL_FILENAME = "intent_model.joblib"


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    if abs(temperature - 1.0) < 1e-6:
        return np.asarray(proba, dtype=np.float64)
    clipped = np.clip(np.asarray(proba, dtype=np.float64), 1e-8, 1.0)
    logits = np.log(clipped) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y_true: list[str], classes: list[str]) -> float:
    index = {label: i for i, label in enumerate(classes)}
    targets = np.array([index[label] for label in y_true])
    best_t = 1.0
    best_nll = float("inf")
    for temperature in np.linspace(0.7, 2.5, 37):
        adjusted = apply_temperature(proba, float(temperature))
        picked = adjusted[np.arange(len(targets)), targets]
        nll = float(-np.mean(np.log(picked + 1e-12)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(temperature)
    return best_t


def build_pipeline(
    *,
    word_features: int,
    char_features: int,
    max_iter: int,
    min_df: int,
) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=word_features,
                    sublinear_tf=True,
                    lowercase=True,
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=min_df,
                    max_features=char_features,
                    sublinear_tf=True,
                    lowercase=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(
        C=4.0,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", classifier)])


def _compact_coefficients(pipeline: Pipeline) -> None:
    classifier = pipeline.named_steps["clf"]
    classifier.coef_ = np.ascontiguousarray(classifier.coef_, dtype=np.float32)
    classifier.intercept_ = np.ascontiguousarray(classifier.intercept_, dtype=np.float32)


class IntentModel:
    def __init__(self, pipeline: Pipeline, temperature: float, metadata: dict | None = None):
        self.pipeline = pipeline
        self.temperature = float(temperature)
        self.metadata = metadata or {}

    @property
    def labels(self) -> list[str]:
        return [str(label) for label in self.pipeline.classes_]

    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, list[str]]:
        proba = np.asarray(self.pipeline.predict_proba(list(texts)), dtype=np.float64)
        adjusted = apply_temperature(proba, self.temperature)
        return adjusted, self.labels

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        proba, classes = self.predict_proba(texts)
        order = np.argsort(-proba, axis=1)
        predictions: list[Prediction] = []
        width = min(3, proba.shape[1])
        for row_i in range(proba.shape[0]):
            top_idx = order[row_i, :width]
            top3 = [(classes[int(col)], float(proba[row_i, int(col)])) for col in top_idx]
            predictions.append(Prediction(intent=top3[0][0], confidence=top3[0][1], top3=top3))
        return predictions

    def predict_one(self, text: str) -> Prediction:
        return self.predict_many([text])[0]


def fit_intent_model(
    texts: list[str],
    labels: list[str],
    *,
    word_features: int = 3500,
    char_features: int = 4500,
    max_iter: int = 400,
    min_df: int = 2,
    calibrate: bool = True,
) -> IntentModel:
    pipeline = build_pipeline(
        word_features=word_features,
        char_features=char_features,
        max_iter=max_iter,
        min_df=min_df,
    )
    pipeline.fit(texts, labels)
    _compact_coefficients(pipeline)
    classes = [str(label) for label in pipeline.classes_]
    temperature = 1.0
    if calibrate and len(texts) >= 40 and len(set(labels)) >= 2:
        try:
            _x_fit, x_cal, _y_fit, y_cal = train_test_split(
                texts,
                labels,
                test_size=0.2,
                random_state=42,
                stratify=labels,
            )
        except ValueError:
            x_cal, y_cal = [], []
        if x_cal:
            raw = np.asarray(pipeline.predict_proba(x_cal), dtype=np.float64)
            temperature = fit_temperature(raw, list(y_cal), classes)
    metadata = {
        "word_features": word_features,
        "char_features": char_features,
        "max_iter": max_iter,
        "min_df": min_df,
        "temperature": temperature,
        "train_rows": len(texts),
        "labels": classes,
    }
    model = IntentModel(pipeline, temperature, metadata)
    # Confirm the compact coefficients still score a row.
    model.predict_one(texts[0])
    return model


def save_model(model: IntentModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model.pipeline,
            "temperature": model.temperature,
            "metadata": model.metadata,
        },
        path,
        compress=3,
    )


def load_model(path: Path) -> IntentModel:
    blob = joblib.load(path)
    return IntentModel(blob["pipeline"], float(blob["temperature"]), blob.get("metadata") or {})
