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
