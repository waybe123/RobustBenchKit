![RobustBenchKit](docs/logo.svg)

# RobustBenchKit

A defensive machine learning robustness evaluation framework featuring controlled distribution shifts, corruption benchmarks, uncertainty calibration, selective prediction, and reliability analysis.

## Install

Python 3.10–3.12 target. Local measurements used CPython 3.12.16 on Windows x64, Intel Core i7-12700H, 16 GB RAM. CPU only. CUDA unverified.

```sh
python -m pip install git+https://github.com/waybe123/RobustBenchKit.git@v1.0.0
robustbenchkit --help
robustbenchkit benchmark --seed 42
```

## Quick start

```python
import numpy as np
from robustbenchkit import CalibrationEngine
print(CalibrationEngine.metrics(np.array([[.8,.2],[.3,.7]]),np.array([0,1])))

```

## Architecture and API

~~~mermaid
flowchart LR
Training --> Models
Validation --> Calibration
Validation --> Thresholds
Models --> Scores
Clean --> Scores
Corruptions --> Scores --> Report
Calibration --> Report
Thresholds --> Report
~~~

ModelAdapter supports zero-based probability columns, torch modules or batch logits functions. Provide features for embeddings. CorruptionEngine.apply expects NHW or NHWC arrays in [0,1]. RobustnessEvaluator(model, ["blur","jpeg"], [1,3]).evaluate((images,labels)) returns per-condition metrics. DistributionShiftEngine resamples examples or changes values. Only the explicit concept simulation modifies labels conditional on inputs.

Use `robustbenchkit corrupt blur 3` for a sample, or evaluate, compare, ood, calibrate and selective for demo experiments. Save a single model record from results.json as each input to `robustbenchkit regression old.json new.json 0.01`. A decrease in accuracy or increase in ECE over tolerance exits nonzero.

## Datasets and limitations

UCI Digits (Alpaydin and Kaynak) and Wine (Aeberhard and Forina), CC BY 4.0 via scikit-learn. ID labels 0–6 split 60/20/20 with stratification. Digits 7–9 are held-out OOD positives. Five scores use confidence, entropy, negative log-sum-exp, regularized global Mahalanobis or nearest embedding distance. Operational cutoffs use ID validation percentiles. FPR95 describes the test ROC only. Calibration fits validation logits. Temperature minimizes NLL, Platt and isotonic operate one class at a time with renormalization. SelectivePredictor picks thresholds on validation and reports held-out risk and coverage. No guaranteed risk bound.

Four independently initialized width-64 dropout MLPs train 18 epochs, batch size 64. Training noise uses different seeds from evaluation. Aware cycles noise, blur and occlusion. Regularized increases weight decay. Model comparisons include initialization variance. Corruptions are local simulations at severity 1, 3 and 5. Mean and worst metrics summarize 36 conditions. Wine uses a 60-tree forest with a 25% holdout. Missing values use training means. No official leaderboard equivalence. P50 covers 30 batches including conversion. The auroc column reports MSP.


See [source](src/robustbenchkit/__init__.py) for signatures and [examples](examples/demo.py) for a runnable use case.
CLI operations share a deterministic experiment driver. Run `robustbenchkit --help` to list commands.

## Reproduction

From a checkout, install `pip install ".[dev]"`, run `pytest --cov=robustbenchkit`, then `python benchmarks/run.py`.
See [JSON](benchmarks/results.json) and [CSV](benchmarks/results.csv) for the detailed records.
Timing is sensitive to system load. Results are local experiments.

![Measured results](benchmarks/chart.png)

### Measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 15.29220330005046, 'peak_ram_mb': 401.383424, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'robustbenchkit': '1.0.0'}}

name|accuracy|macro_f1|train_s|p50_ms|worst|ece|auroc
---|---|---|---|---|---|---|---
standard|0.98814|0.98815|0.51219|0.4314|0.14229|0.010376|0.9605
noise|0.98814|0.98815|0.53322|0.3551|0.14229|0.019256|0.95316
aware|0.98024|0.98015|0.61254|0.50315|0.14625|0.015881|0.94142
regularized|0.98419|0.98412|0.45663|0.39885|0.019763|0.020754|0.9609
wine RF|0.95556||0.1192||||

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.


## License

MIT for original code. Dependencies and external data retain their respective licenses.
