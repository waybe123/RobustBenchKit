"""Local robustness diagnostics for classifiers with zero-based labels."""

import io
from types import SimpleNamespace
import torch
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score


class ModelAdapter:
    def __init__(self, model, features=None):
        self.model = model
        self.features = features
        if not callable(model) and not hasattr(model, "predict_proba"):
            raise TypeError("Expected logits callable or probabilistic classifier")

    def logits(self, x):
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            with torch.no_grad():
                z = (
                    self.model(
                        torch.as_tensor(
                            x,
                            dtype=torch.float32,
                            device=next(self.model.parameters()).device,
                        )
                    )
                    .cpu()
                    .numpy()
                )
        elif hasattr(self.model, "predict_proba"):
            z = np.log(self.model.predict_proba(x).clip(1e-12))
        else:
            z = np.asarray(self.model(x))
        if z.ndim != 2 or len(z) != len(x) or not np.isfinite(z).all():
            raise ValueError("Invalid logits")
        return z

    def probabilities(self, x):
        return softmax(self.logits(x), axis=1)

    def predict(self, x):
        return self.probabilities(x).argmax(1)

    def embed(self, x):
        if self.features is None:
            raise ValueError("Supply an embedding function")
        return self.features(x)

    def mc_dropout(self, x, repeats=10):
        states = {m: m.training for m in self.model.modules()}
        try:
            self.model.eval()
            for m in states:
                if isinstance(m, torch.nn.modules.dropout._DropoutNd):
                    m.train()
            with torch.no_grad():
                return uncertainty(
                    np.stack(
                        [self.model(x).softmax(1).cpu().numpy() for _ in range(repeats)]
                    )
                )
        finally:
            for m, training in states.items():
                m.training = training


def uncertainty(probs):
    p = np.mean(probs, 0)
    return dict(
        mean=p,
        variance=np.var(probs, 0),
        disagreement=(np.argmax(probs, 2) != p.argmax(1)).mean(0),
        entropy=-(p * np.log(p.clip(1e-12))).sum(1),
    )


class CorruptionEngine:
    names = "gaussian_noise salt poisson blur motion defocus brightness contrast jpeg pixelation occlusion color resolution".split()

    def apply(self, x: np.ndarray, kind: str, severity: int, seed=42):
        if severity not in range(1, 6) or kind not in self.names:
            raise ValueError("Unknown condition or severity")
        a = np.array(x, dtype=float, copy=True)
        rng = np.random.default_rng(seed)
        s = severity
        h, w = a.shape[1:3]
        if kind == "gaussian_noise":
            a += rng.normal(0, 0.08 * s, a.shape)
        elif kind == "salt":
            mask = rng.random(a.shape) < 0.06 * s
            a[mask] = rng.integers(2, size=mask.sum())
        elif kind == "poisson":
            scale = 25 / s**2
            a = rng.poisson(a * scale) / scale
        elif kind == "blur":
            a = ndi.gaussian_filter(a, [0, s * 0.3, s * 0.3] + [0] * (a.ndim - 3))
        elif kind == "motion":
            a = ndi.uniform_filter1d(a, s + 1, axis=2)
        elif kind == "defocus":
            y, x = np.ogrid[-s : s + 1, -s : s + 1]
            k = (x * x + y * y <= s * s).astype(float)
            a = ndi.convolve(
                a, (k / k.sum()).reshape((1, *k.shape) + ((1,) if a.ndim == 4 else ()))
            )
        elif kind == "brightness":
            a += 0.12 * s
        elif kind == "contrast":
            a = 0.5 + (a - 0.5) * (1 - 0.18 * s)
        elif kind == "occlusion":
            size = max(1, int(min(h, w) * 0.13 * s))
            for im in a:
                i, j = rng.integers([h - size + 1, w - size + 1])
                im[i : i + size, j : j + size] = 0
        elif kind == "color":
            if a.ndim != 4:
                raise ValueError("Requires RGB")
            a += np.array([1, 0, -1]) * 0.08 * s
        else:
            for j, img in enumerate(a):
                im = Image.fromarray((img * 255).astype("uint8"))
                if kind == "jpeg":
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=max(2, 92 - 18 * s))
                    buf.seek(0)
                    im = Image.open(buf)
                else:
                    im = im.resize((max(1, w // (s + 1)), max(1, h // (s + 1)))).resize(
                        (w, h),
                        Image.Resampling.NEAREST
                        if kind == "pixelation"
                        else Image.Resampling.BILINEAR,
                    )
                a[j] = np.asarray(im) / 255.0
        return a.clip(0, 1)


class DistributionShiftEngine:
    def apply(self, x, y, kind, amount=0.2, seed=42):
        r = np.random.default_rng(seed)
        a = np.array(x, float, copy=True)
        b = np.array(y, copy=True)
        mask = r.random(a.shape) < amount
        if kind == "noise":
            a += r.normal(size=a.shape) * amount * a.std(0)
        elif kind == "missing":
            a[mask] = np.nan
        elif kind == "scale":
            a *= 1 + amount
        elif kind == "outlier":
            a += mask * 6 * a.std(0)
        elif kind == "concept":
            b[mask[:, 0]] = (b[mask[:, 0]] + 1) % len(np.unique(b))
        elif kind in ["label", "category", "covariate"]:
            v = {
                "label": b == b[0],
                "category": a[:, 0] == a[0, 0],
                "covariate": a[:, 0] > np.median(a[:, 0]),
            }[kind]
            p = 1 + 10 * amount * v
            idx = r.choice(len(a), len(a), p=p / p.sum())
            a, b = a[idx], b[idx]
        else:
            raise ValueError(kind)
        return a, b


def metrics(p, y):
    pred = p.argmax(1)
    return dict(
        accuracy=float(np.mean(pred == y)),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        balanced=balanced_accuracy_score(y, pred),
        recall=recall_score(y, pred, average=None, zero_division=0),
    )


class RobustnessEvaluator:
    def __init__(self, model, corruptions, severity_levels):
        self.adapter = ModelAdapter(model)
        self.conditions = corruptions
        self.levels = severity_levels

    def evaluate(self, test_dataset, seed=42):
        x, y = test_dataset
        clean = metrics(self.adapter.probabilities(x), y)
        rows = []
        for kind in self.conditions:
            for level in self.levels:
                a = CorruptionEngine().apply(x, kind, level, seed)
                m = metrics(self.adapter.probabilities(a), y)
                rows.append(
                    dict(
                        condition=kind,
                        severity=level,
                        **m,
                        drop=clean["accuracy"] - m["accuracy"],
                        f1_drop=clean["macro_f1"] - m["macro_f1"],
                        class_drop=clean["recall"] - m["recall"],
                    )
                )
        return SimpleNamespace(
            clean_accuracy=clean["accuracy"],
            clean=clean,
            corruption_metrics=rows,
            worst=min(r["accuracy"] for r in rows),
            mean=np.mean([r["accuracy"] for r in rows]),
        )


class OODDetector:
    def __init__(self, features):
        self.ref = features
        self.center = features.mean(0)
        self.precision = np.linalg.pinv(
            np.cov(features.T) + np.eye(features.shape[1]) * 1e-4
        )

    def scores(self, z, features):
        p = softmax(z, axis=1)
        d = features - self.center
        return dict(
            msp=1 - p.max(1),
            entropy=-(p * np.log(p.clip(1e-12))).sum(1),
            energy=-logsumexp(z, axis=1),
            mahalanobis=np.sqrt(np.maximum(0, ((d @ self.precision) * d).sum(1))),
            neighbor=cdist(features, self.ref).min(1),
        )


class CalibrationEngine:
    def fit(self, z, y, method="temperature"):
        self.method = method
        if method == "temperature":
            self.temp = minimize_scalar(
                lambda t: np.mean(
                    logsumexp(z / t, axis=1) - z[np.arange(len(y)), y] / t
                ),
                bounds=(0.05, 20),
                method="bounded",
            ).x
        else:
            factory = {
                "platt": LogisticRegression,
                "isotonic": lambda: IsotonicRegression(out_of_bounds="clip"),
            }[method]
            self.models = [
                factory().fit(col[:, None] if method == "platt" else col, y == j)
                for j, col in enumerate(z.T)
            ]
        return self

    def predict(self, z):
        if self.method == "temperature":
            return softmax(z / self.temp, axis=1)
        p = np.stack(
            [
                m.predict_proba(c[:, None])[:, 1]
                if self.method == "platt"
                else m.predict(c)
                for c, m in zip(z.T, self.models)
            ],
            1,
        ).clip(1e-10)
        return p / p.sum(1, keepdims=True)

    @staticmethod
    def metrics(p, y):
        confidence = p.max(1)
        correct = p.argmax(1) == y
        bins = np.minimum(9, (confidence * 10).astype(int))
        points = []
        for i in np.unique(bins):
            m = bins == i
            points.append([m.mean(), confidence[m].mean(), correct[m].mean()])
        mass, conf, acc = np.array(points).T
        return dict(
            ece=mass @ abs(conf - acc),
            mce=max(abs(conf - acc)),
            brier=np.mean(((p - np.eye(p.shape[1])[y]) ** 2).sum(1)),
            nll=-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean(),
            diagram=points,
        )


class SelectivePredictor:
    def fit(self, p, y, risk=0.05, coverage=0.8):
        c, r = self.curve(p, y)
        options = np.flatnonzero(r <= risk)
        self.threshold = np.sort(p.max(1))[::-1][options[-1]] if len(options) else 1.1
        self.target = np.quantile(p.max(1), 1 - coverage)
        return self

    def predict(self, p):
        return np.where(p.max(1) >= self.threshold, p.argmax(1), -1)

    def curve(self, p, y):
        order = np.argsort(-p.max(1))
        n = np.arange(1, len(y) + 1)
        return n / len(n), np.cumsum((p.argmax(1) != y)[order]) / n

    def evaluate(self, p, y):
        c, r = self.curve(p, y)
        keep = self.predict(p) >= 0
        target = p.max(1) >= self.target
        return dict(
            aurc=r.mean(),
            coverage=keep.mean(),
            accuracy=(p.argmax(1)[keep] == y[keep]).mean() if keep.any() else None,
            risk_at_target=(p.argmax(1)[target] != y[target]).mean()
            if target.any()
            else None,
            curve=[c, r],
        )


class ReliabilityRegressionChecker:
    def check(self, baseline: dict, current: dict, tolerance=0.01):
        def flatten(r):
            return dict(
                accuracy=r["accuracy"],
                negative_ece=-r["ece"],
                **{
                    f"{m['condition']}-{m['severity']}": m["accuracy"]
                    for m in r["conditions"]
                },
            )

        a, b = map(flatten, (baseline, current))
        return [k for k in a if k not in b or a[k] - b[k] > tolerance]
