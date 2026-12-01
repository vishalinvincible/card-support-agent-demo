"""In-memory desk: the default model, a custom model, and an uploaded batch."""

from __future__ import annotations

import csv
import io
import json
import threading
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from card_support.config import (
    DEFAULT_AUTO_COST,
    DEFAULT_HUMAN_COST,
    DEFAULT_MONTHLY_VOLUME,
    DEFAULT_THRESHOLD,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
)
from card_support.dataset import ATTRIBUTION
from card_support.metrics import high_risk_recall, multiclass_brier, score_classification
from card_support.model import fit_intent_model, load_model
from card_support.paths import artifact_dir, samples_dir
import card_support.agent as agent_runtime
import card_support.providers as provider_runtime
from card_support.context import interpret_followup
from card_support.phrasing import maybe_rephrase, phrasing_available
from card_support.providers import ProviderError
from card_support.policy import CORE_CARD_INTENTS, POLICIES, TIER_LABELS, intent_title, is_high_risk, policy_catalog, policy_for
from card_support.profiles import get_profile, list_profiles, public_profile
from card_support.records import ScoredRow
from card_support.routing import SANDBOX_NOTE, Prediction, decide, resolve_turn
from card_support.simulate import project, route_stats, threshold_curve, validate_pnl
from card_support.uploads import UploadError, parse_upload, require_batch_limit, validate_training_rows

ASSUMPTIONS_NOTE = (
    "Illustrative assumptions. Monthly volume and cost per call are round numbers for the conversation. "
    "They are not a forecast, a quote, or a client result."
)


class Engine:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        artifacts = artifact_dir()
        model_path = artifacts / "intent_model.joblib"
        cache_path = artifacts / "banking77_test_cache.json"
        summary_path = artifacts / "eval_summary.json"
        samples_path = artifacts / "sample_queries.json"
        if not model_path.exists() or not cache_path.exists():
            raise FileNotFoundError(
                "The trained Banking77 model is missing. From the repo, run: uv run card-support train"
            )
        self.default_model = load_model(model_path)
        self.default_rows = [ScoredRow.from_json(row) for row in json.loads(cache_path.read_text(encoding="utf-8"))]
        self.default_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        self.default_samples = (
            json.loads(samples_path.read_text(encoding="utf-8")) if samples_path.exists() else []
        )
        self.default_scores = {
            "accuracy": self.default_summary.get("accuracy"),
            "macro_f1": self.default_summary.get("macro_f1"),
            "brier": self.default_summary.get("brier"),
            "labeled_rows": self.default_summary.get("test_rows", len(self.default_rows)),
            "confusion_highlights": self.default_summary.get("confusion_highlights") or [],
        }
        self.reset()

    def reset(self) -> dict:
        with self.lock:
            self.model = self.default_model
            self.overrides = {}
            self.custom = None
            self.batch = None
            self.pnl_dataset = "banking77"
            self.model_custom = False
            self.model_label = "Banking77"
            self.model_filename = None
            self.sessions = {}
        return self.status()

    def status(self) -> dict:
        with self.lock:
            datasets = [
                {
                    "id": "banking77",
                    "label": "Banking77 test set",
                    "detail": "Scored by the default model shipped with this repo.",
                    "available": True,
                    "rows": len(self.default_rows),
                }
            ]
            if self.custom:
                datasets.append(
                    {
                        "id": "custom",
                        "label": "Uploaded training holdout",
                        "detail": self.custom["filename"],
                        "available": True,
                        "rows": len(self.custom["rows"]),
                    }
                )
            if self.batch:
                datasets.append(
                    {
                        "id": "batch",
                        "label": "Uploaded batch",
                        "detail": self.batch["filename"],
                        "available": True,
                        "rows": len(self.batch["rows"]),
                    }
                )
            return {
                "model_label": self.model_label,
                "model_custom": self.model_custom,
                "model_filename": self.model_filename,
                "phrasing_available": phrasing_available(),
                "pnl_dataset": self.pnl_dataset if self._has_dataset(self.pnl_dataset) else "banking77",
                "scorecard_dataset": "custom" if self.model_custom else "banking77",
                "datasets": datasets,
                "attribution": ATTRIBUTION,
            }

    def _has_dataset(self, dataset_id: str) -> bool:
        if dataset_id == "banking77":
            return True
        if dataset_id == "custom":
            return self.custom is not None
        if dataset_id == "batch":
            return self.batch is not None
        return False

    def bootstrap(self) -> dict:
        status = self.status()
        with self.lock:
            samples = self.custom["samples"] if self.custom else self.default_samples
            overrides = dict(self.overrides)
        return {
            "product": {
                "name": "Card Desk",
                "kicker": "Client pitch demo",
                "deck": "Calibrated intent, narrow tools, and a hard line on fraud and disputes.",
                "author": "Vishal Mehta",
                "author_url": "https://vishalmehta.me",
                "author_line": "Data strategy, analytics, and ML that move the business, and the teams to run them.",
                "cta": "Want to see how this works on your own call center data? Book a free 20-minute call to compare notes.",
                "privacy": "Uploaded files are processed locally in memory on this machine and never leave your laptop.",
            },
            "profiles": list_profiles(),
            "samples": samples,
            "policy": self._catalog(overrides),
            "core_card_count": len(CORE_CARD_INTENTS),
            "intent_count": len(POLICIES),
            "defaults": {
                "threshold": DEFAULT_THRESHOLD,
                "threshold_min": THRESHOLD_MIN,
                "threshold_max": THRESHOLD_MAX,
                "monthly_volume": DEFAULT_MONTHLY_VOLUME,
                "human_cost": DEFAULT_HUMAN_COST,
                "auto_cost": DEFAULT_AUTO_COST,
            },
            "status": status,
            "assumptions_note": ASSUMPTIONS_NOTE,
            "tier_labels": TIER_LABELS,
        }

    def _catalog(self, overrides: dict[str, str]) -> list[dict]:
        rows = policy_catalog(overrides)
        known = {row["intent"] for row in rows}
        for intent in sorted(overrides):
            if intent in known:
                continue
            spec = policy_for(intent, overrides)
            rows.append(
                {
                    "intent": intent,
                    "title": intent_title(intent),
                    "tier": spec.tier,
                    "tier_label": spec.tier_label,
                    "always_escalate": spec.always_escalate,
                    "high_risk": is_high_risk(intent, overrides),
                    "core_card": False,
                    "tools": list(spec.tools),
                    "summary": spec.summary,
                }
            )
        return rows

    def _session(self, customer_id: str) -> dict:
        try:
            fresh = get_profile(customer_id)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        session = self.sessions.get(customer_id)
        if session is None:
            session = {"sandbox": fresh, "turns": [], "memory": [], "seq": 0}
            self.sessions[customer_id] = session
        return session

    def _prior(self, memory: list[dict]) -> dict:
        topics: list[str] = []
        mutations: list[str] = []
        intents: list[str] = []
        for item in memory:
            intents.append(item["intent"])
            for topic in item.get("topics") or []:
                if topic not in topics:
                    topics.append(topic)
            mutations.extend(item.get("mutations") or [])
        return {
            "turn_index": len(memory),
            "prior_topics": topics,
            "prior_intents": intents,
            "mutations": mutations,
            "prior_escalated": any(item.get("escalated") for item in memory),
        }

    def conversation(self, customer_id: str) -> dict:
        try:
            fresh = get_profile(customer_id)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        with self.lock:
            session = self.sessions.get(customer_id)
            if session is None:
                profile = public_profile(fresh)
                turns: list[dict] = []
            else:
                profile = public_profile(session["sandbox"])
                turns = list(session["turns"])
        return {
            "customer_id": customer_id,
            "profile": profile,
            "sandbox_note": SANDBOX_NOTE,
            "turns": turns,
        }

    def reset_conversation(self, customer_id: str) -> dict:
        try:
            get_profile(customer_id)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        with self.lock:
            self.sessions.pop(customer_id, None)
        return self.conversation(customer_id)

    def agent_status(self, engine: str = "auto", ollama_model: str | None = None) -> dict:
        return provider_runtime.provider_catalog(engine, ollama_model)

    def triage(
        self,
        text: str,
        customer_id: str,
        threshold: float,
        rephrase: bool,
        engine: str = "auto",
        ollama_model: str | None = None,
    ) -> dict:
        message = (text or "").strip()
        if not message:
            raise ValueError("Enter a customer message.")
        _volume, _human, _auto, threshold_n = validate_pnl(0, 0, 0, threshold)
        try:
            get_profile(customer_id)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        with self.lock:
            model = self.model
            overrides = dict(self.overrides)
        prediction = model.predict_one(message)
        resolved = provider_runtime.resolve_provider(engine, ollama_model)
        with self.lock:
            session = self._session(customer_id)
            history = [dict(item) for item in session["memory"]]
            prior_turns = [dict(turn) for turn in session["turns"]]
            follow = interpret_followup(message, history, prediction, threshold_n)
            if follow is not None:
                adjusted = Prediction(follow.intent, follow.confidence, [(follow.intent, follow.confidence)])
                keyword_text = f"{message}{follow.keyword_suffix}"
                context_note = (
                    f"{follow.note} The classifier alone had "
                    f"{intent_title(prediction.intent)} at {prediction.confidence:.0%}."
                )
                context = {
                    "applied": True,
                    "note": context_note,
                    "classifier_intent": prediction.intent,
                    "classifier_title": intent_title(prediction.intent),
                    "classifier_confidence": prediction.confidence,
                    "classifier_top3": [
                        {"name": name, "title": intent_title(name), "confidence": score}
                        for name, score in prediction.top3
                    ],
                }
            else:
                adjusted = prediction
                keyword_text = message
                context_note = None
                context = {"applied": False}
            prior = self._prior(history)
            if resolved.provider == "offline":
                result = self._offline_turn(
                    message, session["sandbox"], adjusted, keyword_text, threshold_n, overrides, prior, context_note, rephrase
                )
                result["engine"] = resolved.as_dict()
            else:
                try:
                    result = agent_runtime.run_llm_turn(
                        message=message,
                        profile=session["sandbox"],
                        history=prior_turns,
                        adjusted=adjusted,
                        keyword_text=keyword_text,
                        threshold=threshold_n,
                        overrides=overrides,
                        prior=prior,
                        context_note=context_note,
                        context=context,
                        resolved=resolved,
                    )
                except ProviderError:
                    result = self._offline_turn(
                        message,
                        session["sandbox"],
                        adjusted,
                        keyword_text,
                        threshold_n,
                        overrides,
                        prior,
                        context_note,
                        rephrase,
                    )
                    result["engine"] = {
                        "provider": "offline",
                        "model": None,
                        "label": "Agent: Offline fallback (start Ollama for LLM mode)",
                        "fallback": True,
                        "fallback_reason": "The selected model did not answer, so this turn used the deterministic router.",
                    }
            if "context" not in result or result.get("context") is None:
                result["context"] = context
            else:
                result["context"] = context
            self._store_turn(session, result, customer_id)
        return result

    def _offline_turn(
        self,
        message: str,
        profile: dict,
        adjusted,
        keyword_text: str,
        threshold: float,
        overrides: dict,
        prior: dict,
        context_note: str | None,
        rephrase: bool,
    ) -> dict:
        result = resolve_turn(
            adjusted,
            profile,
            message,
            threshold,
            overrides,
            prior=prior,
            context_note=context_note,
            keyword_text=keyword_text,
        )
        facts = {
            "tier": result["tier"],
            "intent": result["intent"]["name"],
            "tools": [call["output"] for call in result["tool_calls"]],
            "turn_index": prior.get("turn_index", 0),
        }
        result["reply"] = maybe_rephrase(result["reply"], facts, rephrase)
        result["escalation_source"] = "guardrail" if result["escalated"] else None
        result["shadow"] = {
            "intent": result["intent"]["name"],
            "title": result["intent"]["title"],
            "confidence": result["intent"]["confidence"],
            "threshold": threshold,
            "low_confidence": result["low_confidence"],
            "forced_codes": list(result["reason_codes"]),
            "role": "This turn was written by the deterministic router.",
        }
        return result

    def _store_turn(self, session: dict, result: dict, customer_id: str) -> None:
        session["seq"] += 1
        result["turn_id"] = f"{customer_id}-{session['seq']}"
        result["turn_index"] = session["seq"] - 1
        result["profile"] = public_profile(session["sandbox"])
        result["model_label"] = self.model_label
        session["memory"].append(
            {
                "intent": result["intent"]["name"],
                "offers": list(result.get("offers") or []),
                "topics": list(result.get("topics") or []),
                "mutations": list(result.get("mutations") or []),
                "escalated": result["escalated"],
                "query": result["query"],
                "reply": result["reply"],
            }
        )
        session["turns"].append(result)

    def simulate(
        self,
        monthly_volume: float,
        human_cost: float,
        auto_cost: float,
        threshold: float,
        dataset: str | None,
    ) -> dict:
        volume, human, auto, threshold_n = validate_pnl(monthly_volume, human_cost, auto_cost, threshold)
        with self.lock:
            dataset_id = dataset or self.pnl_dataset
            bundle = self._bundle(dataset_id)
            self.pnl_dataset = dataset_id
            overrides = bundle["overrides"]
            rows = bundle["rows"]
        stats = project(rows, volume, human, auto, threshold_n, overrides)
        curve = threshold_curve(rows, volume, human, auto, threshold_n, overrides)
        stats["dataset_id"] = bundle["id"]
        stats["dataset_label"] = bundle["label"]
        stats["scored_by"] = bundle["scored_by"]
        stats["curve"] = curve
        return stats

    def evaluation(self, threshold: float, dataset: str | None) -> dict:
        _volume, _human, _auto, threshold_n = validate_pnl(0, 0, 0, threshold)
        with self.lock:
            dataset_id = dataset or ("custom" if self.model_custom else "banking77")
            bundle = self._bundle(dataset_id)
        risk = high_risk_recall(bundle["rows"], threshold_n, bundle["overrides"])
        stats = route_stats(bundle["rows"], threshold_n, bundle["overrides"])
        scores = bundle["scores"]
        return {
            "dataset_id": bundle["id"],
            "dataset_label": bundle["label"],
            "scored_by": bundle["scored_by"],
            "filename": bundle.get("filename"),
            "rows": len(bundle["rows"]),
            "labeled_rows": scores.get("labeled_rows") or 0,
            "threshold": threshold_n,
            "accuracy": scores.get("accuracy"),
            "macro_f1": scores.get("macro_f1"),
            "brier": scores.get("brier"),
            "confusion_highlights": scores.get("confusion_highlights") or [],
            "high_risk_recall": risk["high_risk_recall"],
            "high_risk_support": risk["high_risk_support"],
            "high_risk_caught": risk["high_risk_caught"],
            "tier_mix": {
                "auto_resolve": stats["auto_resolve_pct"],
                "guardrailed_action": stats["guardrailed_pct"],
                "escalate": stats["escalated_pct"],
            },
            "definition": (
                "High-risk handoff recall is the share of true high-risk queries that this desk escalates. "
                "Fraud, unrecognized charges, disputes, lost or compromised cards, and the other mandatory "
                "handoffs are the high-risk set. A contained call is a miss. Accuracy and macro F1 ignore "
                "the threshold. Recall uses it."
            ),
        }

    def upload_batch(self, filename: str, raw: bytes, threshold: float) -> dict:
        _volume, _human, _auto, threshold_n = validate_pnl(0, 0, 0, threshold)
        parsed = parse_upload(filename, raw)
        require_batch_limit(parsed)
        with self.lock:
            model = self.model
            overrides = dict(self.overrides)
            model_label = self.model_label
        predictions = model.predict_many([row["text"] for row in parsed])
        scored = [
            ScoredRow(
                text=row["text"],
                true_intent=row["intent"],
                pred_intent=prediction.intent,
                confidence=prediction.confidence,
                top3=prediction.top3,
                customer_id=row["customer_id"],
            )
            for row, prediction in zip(parsed, predictions, strict=True)
        ]
        scores = score_classification(scored)
        scores["brier"] = None
        summary = self._batch_summary(scored, threshold_n, overrides, filename or "upload.csv", model_label)
        csv_text = self._scored_csv(scored, threshold_n, overrides)
        with self.lock:
            self.batch = {
                "id": "batch",
                "filename": filename or "upload.csv",
                "label": f"Uploaded batch ({filename or 'upload.csv'})",
                "scored_by": model_label,
                "rows": scored,
                "scores": scores,
                "overrides": overrides,
                "csv": csv_text,
                "summary": summary,
            }
            self.pnl_dataset = "batch"
        summary["status"] = self.status()
        return summary

    def upload_train(self, filename: str, raw: bytes) -> dict:
        parsed = parse_upload(filename, raw)
        overrides = validate_training_rows(parsed)
        texts = [row["text"] for row in parsed]
        labels = [row["intent"] or "" for row in parsed]
        try:
            x_train, x_test, y_train, y_test = train_test_split(
                texts,
                labels,
                test_size=0.25,
                random_state=42,
                stratify=labels,
            )
        except ValueError as exc:
            raise UploadError(
                "Could not build a stratified holdout. Each intent needs enough rows to appear in both splits."
            ) from exc
        model = fit_intent_model(
            list(x_train),
            list(y_train),
            word_features=2000,
            char_features=2500,
            max_iter=200,
            min_df=1,
            calibrate=len(x_train) >= 40,
        )
        predictions = model.predict_many(list(x_test))
        proba, classes = model.predict_proba(list(x_test))
        brier = multiclass_brier(list(y_test), np.asarray(proba), classes)
        scored = [
            ScoredRow(
                text=text,
                true_intent=label,
                pred_intent=prediction.intent,
                confidence=prediction.confidence,
                top3=prediction.top3,
            )
            for text, label, prediction in zip(x_test, y_test, predictions, strict=True)
        ]
        scores = score_classification(scored)
        scores["brier"] = brier
        samples = []
        seen = set()
        for text, label in zip(texts, labels):
            if label in seen:
                continue
            seen.add(label)
            samples.append({"text": text, "intent": label, "title": intent_title(label), "core_card": label in CORE_CARD_INTENTS})
            if len(samples) >= 12:
                break
        safe_name = filename or "labeled.csv"
        with self.lock:
            self.model = model
            self.overrides = overrides
            self.model_custom = True
            self.model_label = f"Custom model ({safe_name})"
            self.model_filename = safe_name
            self.custom = {
                "id": "custom",
                "filename": safe_name,
                "label": f"Uploaded training holdout ({safe_name})",
                "scored_by": f"Custom model trained on the other rows of {safe_name}",
                "rows": scored,
                "scores": scores,
                "overrides": overrides,
                "samples": samples,
                "train_rows": len(x_train),
                "test_rows": len(x_test),
            }
            self.batch = None
            self.pnl_dataset = "custom"
        evaluation = self.evaluation(DEFAULT_THRESHOLD, "custom")
        return {
            "filename": safe_name,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "labels": sorted(set(labels)),
            "routing_overrides": overrides,
            "evaluation": evaluation,
            "status": self.status(),
            "note": "The live workbench, the P&L mix, and the scorecard now use this model. Reset returns to Banking77.",
        }

    def scored_csv(self) -> str:
        with self.lock:
            if not self.batch:
                raise ValueError("Score a batch before downloading results.")
            return self.batch["csv"]

    def sample_file(self, kind: str) -> tuple[str, bytes]:
        name = {"triage": "sample_triage.csv", "labeled": "sample_labeled.csv"}.get(kind)
        if not name:
            raise ValueError("Unknown sample. Choose triage or labeled.")
        path = samples_dir() / name
        if not path.exists():
            raise ValueError("The sample file is missing from the package.")
        return name, path.read_bytes()

    def _bundle(self, dataset_id: str) -> dict:
        if dataset_id == "banking77":
            return {
                "id": "banking77",
                "label": "Banking77 test set",
                "scored_by": "Banking77 default model",
                "filename": None,
                "rows": self.default_rows,
                "scores": self.default_scores,
                "overrides": {},
            }
        if dataset_id == "custom":
            if not self.custom:
                raise ValueError("No custom model is loaded. Train on a labeled file, or use the Banking77 test set.")
            return self.custom
        if dataset_id == "batch":
            if not self.batch:
                raise ValueError("No batch is loaded. Upload a CSV or JSONL file first.")
            return self.batch
        raise ValueError("Dataset must be banking77, custom, or batch.")

    def _batch_summary(self, rows: list[ScoredRow], threshold: float, overrides: dict, filename: str, model_label: str) -> dict:
        stats = route_stats(rows, threshold, overrides)
        scores = score_classification(rows)
        risk = high_risk_recall(rows, threshold, overrides)
        low_confidence_count = sum(1 for row in rows if row.confidence < threshold)
        return {
            "filename": filename,
            "model_label": model_label,
            "total_rows": len(rows),
            "auto_resolve_pct": stats["auto_resolve_pct"],
            "guardrailed_pct": stats["guardrailed_pct"],
            "escalated_pct": stats["escalated_pct"],
            "low_confidence_count": low_confidence_count,
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "high_risk_recall": risk["high_risk_recall"],
            "high_risk_support": risk["high_risk_support"],
            "labeled_rows": scores["labeled_rows"],
            "threshold": threshold,
            "note": "Batch scoring uses the policy router. It does not post ledger changes.",
        }

    def _scored_csv(self, rows: list[ScoredRow], threshold: float, overrides: dict[str, str]) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "text",
                "customer_id",
                "intent_true",
                "intent_pred",
                "confidence",
                "routing_tier",
                "escalated",
                "contained",
                "low_confidence",
                "keyword_escalation",
                "high_risk_true",
                "high_risk_caught",
            ]
        )
        for row in rows:
            decision = decide(row.pred_intent, row.confidence, row.top3, row.text, threshold, overrides)
            high = bool(row.true_intent) and is_high_risk(row.true_intent or "", overrides)
            writer.writerow(
                [
                    row.text,
                    row.customer_id or "",
                    row.true_intent or "",
                    row.pred_intent,
                    f"{row.confidence:.6f}",
                    decision.tier,
                    str(decision.escalated).lower(),
                    str(decision.contained).lower(),
                    str(decision.low_confidence).lower(),
                    str("keyword" in decision.reason_codes).lower(),
                    str(high).lower(),
                    "" if not high else str(decision.escalated).lower(),
                ]
            )
        return buffer.getvalue()


def read_upload(path: Path) -> bytes:
    return path.read_bytes()
