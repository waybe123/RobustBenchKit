# robustbenchkit measurements

{'seed': 42, 'device': 'CPU', 'peak_vram_mb': None, 'python': '3.12.16', 'os': 'Windows', 'threads': 20, 'ram_gb': 16.87, 'cpu': 'Intel64 Family 6 Model 154 Stepping 3, GenuineIntel', 'runtime_s': 15.29220330005046, 'peak_ram_mb': 401.383424, 'versions': {'numpy': '2.5.5', 'psutil': '7.2.2', 'matplotlib': '3.11.2', 'robustbenchkit': '1.0.0'}}

name|accuracy|macro_f1|train_s|p50_ms|worst|ece|auroc
---|---|---|---|---|---|---|---
standard|0.98814|0.98815|0.51219|0.4314|0.14229|0.010376|0.9605
noise|0.98814|0.98815|0.53322|0.3551|0.14229|0.019256|0.95316
aware|0.98024|0.98015|0.61254|0.50315|0.14625|0.015881|0.94142
regularized|0.98419|0.98412|0.45663|0.39885|0.019763|0.020754|0.9609
wine RF|0.95556||0.1192||||

See README for datasets, method and limitations. RAM is cumulative process peak on Windows. GPU memory was not measured.
