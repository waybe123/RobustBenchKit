from time import perf_counter
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
from . import (
    ModelAdapter,
    RobustnessEvaluator,
    CorruptionEngine,
    DistributionShiftEngine,
    CalibrationEngine,
    SelectivePredictor,
    OODDetector,
    uncertainty,
    ReliabilityRegressionChecker,
)


def run(command="benchmark", inputs=(), seed=42):
    if command == "regression":
        a, b = [json.loads(Path(f).read_text()) for f in inputs[:2]]
        failures = ReliabilityRegressionChecker().check(
            a, b, float(inputs[2]) if len(inputs) > 2 else 0.01
        )
        if failures:
            raise SystemExit("Regression in " + str(failures))
        return "Pass"
    torch.set_num_threads(2)
    data = load_digits()
    x = data.images / 16.0
    y = data.target
    if command == "corrupt":
        return (
            CorruptionEngine()
            .apply(
                x[:1],
                inputs[0] if inputs else "blur",
                int(inputs[1]) if inputs else 2,
                seed=seed,
            )
            .tolist()
        )
    tr, test, yt, ye = train_test_split(
        x[y < 7], y[y < 7], stratify=y[y < 7], random_state=seed, test_size=0.2
    )
    tr, val, yt, yv = train_test_split(
        tr, yt, stratify=yt, random_state=seed, test_size=0.25
    )
    rows = []
    ensemble = []
    for j, mode in enumerate(["standard", "noise", "aware", "regularized"]):
        torch.manual_seed(seed + j)
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 7),
        )
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.01, weight_decay=0.2 if j == 3 else 0.01
        )
        start = perf_counter()
        for epoch in range(18):
            a = tr
            if j in (1, 2):
                kind = (
                    "gaussian_noise"
                    if j == 1
                    else ["gaussian_noise", "blur", "occlusion"][epoch % 3]
                )
                a = CorruptionEngine().apply(tr, kind, 2, seed + 100 + epoch)
            for idx in torch.randperm(len(a)).split(64):
                loss = nn.functional.cross_entropy(
                    model(torch.tensor(a, dtype=torch.float32)[idx]),
                    torch.tensor(yt, dtype=torch.long)[idx],
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        elapsed = perf_counter() - start
        adapter = ModelAdapter(
            model,
            lambda a: model[:3](torch.tensor(a, dtype=torch.float32)).detach().numpy(),
        )
        result = RobustnessEvaluator(
            model, [n for n in CorruptionEngine.names if n != "color"], [1, 3, 5]
        ).evaluate((test, ye), seed)
        times = []
        for _ in range(30):
            t = perf_counter()
            z = adapter.logits(test)
            times.append(perf_counter() - t)
        p = adapter.probabilities(test)
        ensemble.append(p)
        pv = adapter.probabilities(val)
        calibration = {
            method: CalibrationEngine.metrics(
                CalibrationEngine().fit(adapter.logits(val), yv, method).predict(z), ye
            )
            for method in ["temperature", "platt", "isotonic"]
        }
        select = SelectivePredictor().fit(pv, yv).evaluate(p, ye)
        detector = OODDetector(adapter.embed(tr))
        joined = np.concatenate([test, x[y >= 7]])
        labels = np.arange(len(joined)) >= len(test)
        validation = detector.scores(adapter.logits(val), adapter.embed(val))
        ood = {}
        for k, score in detector.scores(
            adapter.logits(joined), adapter.embed(joined)
        ).items():
            fpr, tpr, _ = roc_curve(labels, score)
            threshold = np.quantile(validation[k], 0.95)
            ood[k] = dict(
                auroc=roc_auc_score(labels, score),
                aupr=average_precision_score(labels, score),
                fpr95=fpr[tpr >= 0.95][0],
                threshold=threshold,
                test_ood_recall=(score[labels] >= threshold).mean(),
            )
        rows.append(
            dict(
                name=mode,
                train_s=elapsed,
                p50_ms=np.median(times) * 1000,
                samples_s=len(test) / np.mean(times),
                **result.clean,
                mean=result.mean,
                worst=result.worst,
                conditions=result.corruption_metrics,
                **CalibrationEngine.metrics(p, ye),
                calibration=calibration,
                selective=select,
                ood=ood,
                auroc=ood["msp"]["auroc"],
                dropout_variance=adapter.mc_dropout(
                    torch.tensor(test, dtype=torch.float32)
                )["variance"]
                .mean()
                .item(),
            )
        )
    u = uncertainty(np.stack(ensemble))
    rows[0]["ensemble"] = dict(
        accuracy=(u["mean"].argmax(1) == ye).mean(),
        disagreement=u["disagreement"].mean(),
    )
    x, y = load_wine(return_X_y=True)
    a, b, c, d = train_test_split(x, y, stratify=y, random_state=seed)
    t = perf_counter()
    m = RandomForestClassifier(n_estimators=60, random_state=seed).fit(a, c)
    duration = perf_counter() - t
    shifts = {}
    for kind in [
        "noise",
        "outlier",
        "scale",
        "missing",
        "label",
        "category",
        "covariate",
        "concept",
    ]:
        xx, yy = DistributionShiftEngine().apply(b, d, kind, seed=seed)
        shifts[kind] = m.score(np.where(np.isnan(xx), a.mean(0), xx), yy)
    rows.append(
        dict(name="wine RF", accuracy=m.score(b, d), train_s=duration, shifts=shifts)
    )
    if command in ("ood", "selective", "calibrate"):
        return [
            r["calibration" if command == "calibrate" else command] for r in rows[:-1]
        ]
    return rows
