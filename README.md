# ET-BERT: Encrypted Network Traffic Classification

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF)
![CUDA](https://img.shields.io/badge/GPU-CUDA-green)
![Status](https://img.shields.io/badge/ET--BERT%20Runs-4%20Completed-success)
![Feature Analysis](https://img.shields.io/badge/Feature%20Analysis-Completed-success)

**[Phase 1 notebook](notebooks/ET_BERT_1_Epoch.ipynb) · [Phase 2 notebook](notebooks/ET_BERT_2_Epochs.ipynb) · [Darknet notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-classification?scriptVersionId=382508243) · [Feature analysis on Kaggle](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) · [Feature Engineering](#96-darknet-feature-engineering-results) · [Results](#9-experimental-results) · [Visualizations](#10-performance-visualizations)**

## 1. Project Overview

This project investigates the effectiveness of ET-BERT, a
pretrained transformer-based deep learning model, for
encrypted network traffic classification.

The project comprises four fine-tuning runs across two datasets: two packet-level CSTNET-TLS 1.3 experiments and two CIC-Darknet2020 flow-statistics classification tasks. All use the original pretrained ET-BERT model, vocabulary and classifier implementation, with task-specific preprocessing.

The primary objectives are to evaluate classification performance under limited fine-tuning, investigate informative numerical flow features using classical machine learning, and maintain reproducible experimental workflows.

The one-epoch baseline achieved **80.42% test accuracy** and **80.76% weighted F1-score**. The two-epoch experiment achieved **88.22% test accuracy** and **88.34% weighted F1-score**, improving test accuracy by **7.80 percentage points** and reducing classification errors by **39.85%** across 120 traffic classes.

The Darknet extension achieved **98.56% traffic classification accuracy** across four classes and **91.20% application classification accuracy** across eight classes. These are separate tasks with different label spaces and input representations, not directly comparable benchmarks.

A complementary CPU-based Darknet feature importance study uses Mutual Information and Random Forest to select 10 features per task from 79 numerical candidates (87.34% dimensionality reduction). The study is independent of ET-BERT fine-tuning. [Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) · [GitHub notebook](notebooks/et-bert-darknet-feature-importance-analysis.ipynb) · [Feature analysis results](#96-darknet-feature-engineering-results).

**Feature engineering at a glance:** 141,530 records · 79 → 64 → 10 features per task · 87.34% dimensionality reduction · 98.57% / 90.36% Random Forest validation accuracy (all 64 usable features).

**Author:** Ifti Ahmed

| Experiment | Test accuracy | Weighted F1 | Runtime |
|---|---:|---:|---:|
| Phase 1 — [One epoch](notebooks/ET_BERT_1_Epoch.ipynb) | 80.42% | 80.76% | 2.41 h |
| Phase 2 — [Two epochs](notebooks/ET_BERT_2_Epochs.ipynb) | **88.22%** | **88.34%** | 4.82 h |
| Darknet — Traffic (2 epochs) | 98.56% | 98.56% | 1.325 h |
| Darknet — Application (2 epochs) | 91.20% | 91.05% | 1.327 h |

## 2. Project Highlights

- 581,709 CSTNET packet samples and 141,530 retained Darknet flow records (723,239 records across the two selected datasets, not a count of unique flows)
- 120 CSTNET classes, four Darknet traffic classes and eight Darknet application classes
- Transfer learning using pretrained ET-BERT
- GPU-accelerated fine-tuning using dual NVIDIA Tesla T4 GPUs
- Original CSTNET splits preserved; group-aware Darknet splitting with exact encoded-input overlap checks
- Automated dataset and pretrained model acquisition
- Dataset integrity and checkpoint compatibility verification
- Multiclass classification performance analysis
- 45 visualizations: 31 deep learning performance figures (16 CSTNET and 15 Darknet) and 14 feature analysis figures
- CPU-based feature engineering, Mutual Information, Random Forest and consensus feature selection across two Darknet tasks
- Documented Jupyter notebook workflows and exported evaluation artifacts

## 3. Technologies and Technical Skills

| Category | Technologies and Skills |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Transformers, Transfer Learning |
| Data Processing | NumPy, Pandas, scikit-learn, CSV, JSON |
| Visualization | Matplotlib, Seaborn |
| GPU Computing | NVIDIA CUDA, PyTorch DataParallel |
| Machine Learning | Model Fine-Tuning, Multiclass Classification, Random Forest, Mutual Information, Feature Selection |
| Evaluation | Accuracy, Precision, Recall, F1-Score |
| Performance Analysis | Confusion Matrix, Class-Level Analysis |
| Environment | Kaggle, Jupyter Notebook, Linux |
| Version Control | Git, GitHub |

## 4. ET-BERT Architecture

ET-BERT (Encrypted Traffic Bidirectional Encoder
Representations from Transformers) learns contextual
representations of encrypted network traffic.

The model applies transformer-based attention mechanisms
to traffic representations, enabling downstream traffic
classification through supervised fine-tuning.

This project uses the original pretrained architecture
rather than implementing or pretraining a new model.

| Architecture Parameter | Configuration |
|---|---|
| Encoder | Transformer |
| Transformer Layers | 12 |
| Attention Heads | 12 |
| Hidden Size | 768 |
| Feedforward Size | 3072 |
| Activation Function | GELU |
| Dropout | 0.1 |
| Configured Input Sequence Length | 128 (CSTNET), 160 (Darknet) |

## 5. Dataset

### 5.1 CSTNET-TLS 1.3

The original experiments use the CSTNET-TLS 1.3
dataset released by the ET-BERT authors.

Both the packet-level and flow-level datasets were
examined before selecting the larger packet-level
dataset for fine-tuning.

### Dataset Comparison

| Dataset | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Packet-level (selected) | 465,367 | 58,171 | 58,171 | 581,709 |
| Flow-level | 37,097 | 4,638 | 4,637 | 46,372 |

### Selected Dataset Distribution

| Dataset Split | Samples |
|---|---:|
| Training | 465,367 |
| Validation | 58,171 |
| Testing | 58,171 |
| **Total** | **581,709** |

**Number of traffic classes:** 120

The original dataset splits were preserved.
No subsampling or custom dataset generation was performed.

### 5.2 CIC-Darknet2020

The Darknet extension uses a [Kaggle mirror](https://www.kaggle.com/datasets/peterfriedrich1/cicdarknet2020-internet-traffic) of the [CIC-Darknet2020 dataset](https://www.unb.ca/cic/datasets/darknet2020.html). Equivalence to the original distribution has not been independently verified.

| Dataset split | Records |
|---|---:|
| Original records | 141,531 |
| Excluded malformed record | 1 |
| Training | 113,228 |
| Validation | 14,128 |
| Testing | 14,174 |
| Total retained | 141,530 |

Both Darknet tasks use the same retained records and partitions. Traffic labels are Non-Tor, NonVPN, Tor and VPN. Application labels are Audio-Streaming, Browsing, Chat, Email, File-Transfer, P2P, VOIP and Video-Streaming.

The partition counts above apply to ET-BERT fine-tuning. The separate CPU feature engineering study uses 113,201 training, 14,167 validation and 14,162 test records from the same retained dataset (see Section 7).

## 6. Experimental Environment

| Component | Configuration |
|---|---|
| Platform | Kaggle |
| Operating System | Linux |
| Python | 3.13.16 |
| PyTorch | 2.11.0 |
| CUDA | 13.0 |
| GPU | 2 x NVIDIA Tesla T4 |
| GPU Memory | Approximately 15 GB per GPU |
| Training Precision | FP32 |
| NumPy | 2.1.3 |

The environment table above describes the GPU experiments. The separate CPU feature engineering environment is documented in Section 13.

## 7. Experimental Methodology

The experimental workflow consists of the following stages:

1. Configure and verify the GPU-enabled environment.
2. Clone the official ET-BERT repository.
3. Acquire and verify the original dataset archives.
4. Compare packet-level and flow-level dataset sizes.
5. Prepare the selected dataset using the original
   ET-BERT dataset conversion function.
6. Download and verify the pretrained model.
7. Configure training dependencies and hyperparameters.
8. Fine-tune the original classification model.
9. Evaluate classification performance.
10. Generate and export experimental results.

### Darknet preprocessing and fine-tuning

- Validate CSV field counts, normalize labels, exclude malformed records and remove identifiers and constant numerical features.
- Retain 64 numerical features; group identical raw feature vectors and use joint-label stratified group splitting (seed 7).
- Fit median imputation and standardization on the training partition only.
- Quantize standardized values to six decimal places and encode each as two four-character hexadecimal tokens using the original ET-BERT vocabulary.
- Resolve exact encoded-input collisions across partitions, refitting preprocessing on the revised training partition. Verify zero exact encoded-input overlap, unknown tokens and truncation in the final partitions.
- Preserve the original imbalanced class distributions without oversampling.
- Fine-tune separate four-class and eight-class classifiers from the pretrained checkpoint using two epochs each.
- Reconstruct evaluation metrics from the original GPU confusion matrices and training logs on CPU.

This adapts flow statistics to ET-BERT inputs; it does not reproduce the original packet representation. Exact overlap checks do not establish capture-level independence.

### Reproducibility

The experiment uses the following official ET-BERT
repository commit:

`d59470624acd11405f9e88da650cf3bf65521e9a`

The original classifier implementation was retained,
except for a minor filesystem path adjustment required
for compatibility with the Kaggle environment.

### Darknet Feature Engineering Methodology

This independent classical machine learning study uses the same CIC-Darknet2020 mirror and 141,530 valid records, but a separate joint-label stratified group split (seed 7): 113,201 training, 14,167 validation and 14,162 test records. Identical raw feature vectors are grouped before splitting (117,013 groups). Identifiers and labels are excluded from predictors. Fifteen constant features are removed from 79 numerical candidates; median imputation is fitted on training data only.

Pearson correlation (absolute threshold 0.95) is used to diagnose redundancy. All 64 usable features are retained for initial ranking. Mutual Information (three neighbors, discrete-feature mask) and Random Forest impurity importance are computed using training data only. Two Random Forest classifiers use 100 trees, maximum depth 20, minimum leaf size 2, balanced class weights, square-root feature sampling and four CPU workers. The final ranking averages MI and RF ranks equally, with MI rank as the first tie-breaker. Ten features are selected independently per task.

[Feature engineering notebook on Kaggle](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) · [GitHub notebook](notebooks/et-bert-darknet-feature-importance-analysis.ipynb)

## 8. Training Configuration

| Hyperparameter | Value |
|---|---|
| Training Epochs | CSTNET: 1 and 2; Darknet: 2 per task |
| Batch Size | 32 (CSTNET), 64 (Darknet) |
| Learning Rate | 2e-5 |
| Sequence Length | 128 (CSTNET), 160 (Darknet) |
| Optimizer | AdamW |
| Learning Rate Scheduler | Linear |
| Warmup Ratio | 0.1 |
| Random Seed | 7 |
| Embedding | word_pos_seg |
| Encoder | Transformer |
| Attention Mask | fully_visible |
| Pooling | First Token |

Each run was initialized from the original pretrained ET-BERT checkpoint. CSTNET uses the complete packet-level training split; Darknet uses its prepared flow-statistics training split.

## 9. Experimental Results

### 9.1 CSTNET Comparative Performance

| Evaluation Metric | 1 Epoch | 2 Epochs |
|---|---:|---:|
| Validation Accuracy | 80.46% | 88.26% |
| Test Accuracy | 80.42% | 88.22% |
| Macro Precision | 81.62% | 88.56% |
| Macro Recall | 80.17% | 88.19% |
| Macro F1-Score | 80.57% | 88.26% |
| Weighted Precision | 81.74% | 88.67% |
| Weighted Recall | 80.42% | 88.22% |
| Weighted F1-Score | 80.76% | 88.34% |
| Reported Training Loss Reduction | 81.93% | 91.04% |
| Model Execution Time | 2.41 hours | 4.82 hours |

### 9.2 Test Classification Summary

| Metric | 1 Epoch | 2 Epochs |
|---|---:|---:|
| Total Test Samples | 58,171 | 58,171 |
| Correct Predictions | 46,780 | 51,319 |
| Incorrect Predictions | 11,391 | 6,852 |

The two-epoch run correctly classified 4,539 additional test samples, reducing errors by 39.85% relative to the baseline. Weighted F1 improved by 7.58 percentage points. The recorded model execution time approximately doubled.

### 9.3 Training Loss Analysis

| Metric | 1 Epoch | 2 Epochs |
|---|---:|---:|
| First Reported Average Loss | 4.814 | 4.821 |
| Final Reported Average Loss | 0.870 | 0.432 |
| Lowest Reported Average Loss | 0.829 | 0.412 |

The percentage reduction compares the first and last reported training loss averages, rather than complete epoch-level averages. Within the two-epoch run, validation accuracy increased from 82.00% after the first epoch to 88.26% after the second.

Both runs started independently from the original pretrained checkpoint. The total learning-rate schedule and warmup duration differed with the epoch count; the two-epoch run was not a continuation of the one-epoch baseline.

### 9.4 Validation Progression

| Run | After epoch 1 | After epoch 2 |
|---|---:|---:|
| Phase 1 | 80.46% | — |
| Phase 2 | 82.00% | 88.26% |

Within Phase 2, validation accuracy increased by 6.26 percentage points. The two configurations share the same original dataset splits and initialization, but their learning-rate schedules differ. The comparison therefore measures the observed performance of the two configurations, not the isolated causal effect of adding an epoch.

### 9.5 Darknet Classification Results

| Metric | Traffic | Application |
|---|---:|---:|
| Classes | 4 | 8 |
| Final validation accuracy | 98.41% | 90.56% |
| Test accuracy | 98.56% | 91.20% |
| Macro precision | 97.96% | 83.19% |
| Macro recall | 96.27% | 81.27% |
| Macro F1 | 97.07% | 81.47% |
| Weighted precision | 98.58% | 91.40% |
| Weighted recall | 98.56% | 91.20% |
| Weighted F1 | 98.56% | 91.05% |
| Correct predictions | 13,970 | 12,927 |
| Incorrect predictions | 204 | 1,247 |
| Test records | 14,174 | 14,174 |
| GPU task execution time | 1.325 h | 1.327 h |

Combined GPU task execution time was 2.652 hours, excluding other notebook stages. The lower application macro F1 reflects uneven class-level performance, notably Email and VOIP. See [combined metrics](darknet/combined_metrics.csv), [traffic metrics](darknet/traffic/per_class_metrics.csv) and [application metrics](darknet/application/per_class_metrics.csv).

### 9.6 Darknet Feature Engineering Results

**[Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) · [GitHub notebook](notebooks/et-bert-darknet-feature-importance-analysis.ipynb) · [All analytical results](feature_analysis/results/) · [Feature engineering figures](#104-darknet-feature-engineering-visualizations-14-figures)**

#### Random Forest validation results

| Metric | Traffic | Application |
|---|---:|---:|
| Validation accuracy | 98.57% | 90.36% |
| Macro F1 | 96.84% | 81.20% |
| Weighted F1 | 98.57% | 90.59% |
| Balanced accuracy | 96.34% | 83.00% |
| Training time (saved run) | 14.38 s | 18.10 s |

These results use all 64 usable features, not the selected subsets. They are validation metrics, not ET-BERT test metrics, and the different partitions preclude a controlled direct comparison. [Full validation metrics](feature_analysis/results/random_forest_validation_metrics.csv).

#### Final feature selection

| Rank | Traffic | Application |
|---:|---|---|
| 1 | Packet Length Mean | Dst Port |
| 2 | Average Packet Size | Idle Max |
| 3 | FWD Init Win Bytes | Src Port |
| 4 | Flow IAT Max | Idle Mean |
| 5 | Flow IAT Min | Flow IAT Max |
| 6 | Idle Max | Idle Min |
| 7 | Flow Duration | Flow Duration |
| 8 | Flow IAT Mean | Fwd Packets/s |
| 9 | Total Length of Fwd Packet | Flow IAT Mean |
| 10 | Fwd Packets/s | Fwd IAT Max |

The five shared features are Flow Duration, Flow IAT Max, Flow IAT Mean, Fwd Packets/s and Idle Max. The selected subsets retain 10 of 64 usable features (84.38% reduction), or 10 of 79 original numerical candidates (87.34% reduction). One highly correlated pair remains in the traffic subset and two in the application subset.

[Traffic ranking](feature_analysis/results/traffic_combined_feature_ranking.csv) · [Application ranking](feature_analysis/results/application_combined_feature_ranking.csv) · [Selection summary](feature_analysis/results/feature_selection_summary.csv) · [Shared features](feature_analysis/results/selected_feature_overlap.csv)

## 10. Performance Visualizations

All four fine-tuning runs and the independent feature engineering study are documented below. Each figure links directly to its corresponding PNG file.

### 10.1 Phase 1: One-Epoch Experiment (7 Figures)

#### 10.1.1 Training Loss Curve

![Phase 1 — Training Loss Curve](visualizations/1_epoch/training_loss_curve.png)

The first and final reported average losses were 4.814 and 0.870, respectively (81.93% reduction).

#### 10.1.2 Validation and Test Accuracy

![Phase 1 — Validation and Test Accuracy](visualizations/1_epoch/accuracy_comparison.png)

Validation accuracy was 80.46% and test accuracy was 80.42%.

#### 10.1.3 Classification Metrics

![Phase 1 — Classification Metrics](visualizations/1_epoch/classification_metrics.png)

Macro F1 was 80.57% and weighted F1 was 80.76%.

#### 10.1.4 Normalized Confusion Matrix

![Phase 1 — Normalized Confusion Matrix](visualizations/1_epoch/confusion_matrix_heatmap.png)

The 120-class matrix reveals correct classifications along the diagonal and confusion between classes off the diagonal.

#### 10.1.5 Per-Class F1-Scores

![Phase 1 — Per-Class F1-Scores](visualizations/1_epoch/per_class_f1_scores.png)

73 of 120 classes reached an F1-score of at least 80%.

#### 10.1.6 Top 10 Performing Classes

![Phase 1 — Top 10 Performing Classes](visualizations/1_epoch/top_10_classes.png)

The strongest class reached an F1-score of 98.80%.

#### 10.1.7 Bottom 10 Performing Classes

![Phase 1 — Bottom 10 Performing Classes](visualizations/1_epoch/bottom_10_classes.png)

The lowest F1-score was 32.48%; five classes scored below 50%.

### 10.2 Phase 2: Two-Epoch Experiment (9 Figures)

#### 10.2.1 Training Loss Curve

![Phase 2 — Training Loss Curve](visualizations/2_epochs/training_loss_curve.png)

The reported loss declined from 4.821 to 0.432 across two epochs (91.04% reduction); the lowest recorded average was 0.412.

#### 10.2.2 Validation and Test Accuracy

![Phase 2 — Validation and Test Accuracy](visualizations/2_epochs/accuracy_comparison.png)

Final validation accuracy was 88.26% and test accuracy was 88.22%.

#### 10.2.3 Classification Metrics

![Phase 2 — Classification Metrics](visualizations/2_epochs/classification_metrics.png)

Macro F1 reached 88.26% and weighted F1 reached 88.34%, indicating improvements in both class-averaged and support-weighted performance.

#### 10.2.4 Normalized Confusion Matrix

![Phase 2 — Normalized Confusion Matrix](visualizations/2_epochs/confusion_matrix_heatmap.png)

The normalized matrix shows the distribution of predictions for each true class after two epochs. It supports class-level error analysis.

#### 10.2.5 Per-Class F1-Scores

![Phase 2 — Per-Class F1-Scores](visualizations/2_epochs/per_class_f1_scores.png)

103 of 120 classes reached an F1-score of at least 80%, compared with 73 in Phase 1.

#### 10.2.6 Top 10 Performing Classes

![Phase 2 — Top 10 Performing Classes](visualizations/2_epochs/top_10_classes.png)

Class 74 achieved the highest F1-score, 99.20%.

#### 10.2.7 Bottom 10 Performing Classes

![Phase 2 — Bottom 10 Performing Classes](visualizations/2_epochs/bottom_10_classes.png)

The lowest F1-score improved to 58.40% (class 100), and no class scored below 50%.

#### 10.2.8 Validation Accuracy Progression

![Phase 2 — Validation Accuracy Progression](visualizations/2_epochs/validation_accuracy_progression.png)

Validation accuracy increased from 82.00% to 88.26% within Phase 2.

#### 10.2.9 One-Epoch vs. Two-Epoch Comparison

![Phase 2 — One-Epoch vs. Two-Epoch Comparison](visualizations/2_epochs/experiment_comparison.png)

The two-epoch configuration improved test accuracy by 7.80 percentage points and weighted F1 by 7.58 percentage points, while recorded execution time approximately doubled.

### 10.3 Darknet Experiments (15 Figures)

#### Traffic classification

**Training Loss Curve**

![Traffic — Training Loss Curve](darknet/traffic/visualizations/training_loss_curve.png)

**Accuracy Comparison**

![Traffic — Accuracy Comparison](darknet/traffic/visualizations/accuracy_comparison.png)

**Classification Metrics**

![Traffic — Classification Metrics](darknet/traffic/visualizations/classification_metrics.png)

**Confusion Matrix Heatmap**

![Traffic — Confusion Matrix Heatmap](darknet/traffic/visualizations/confusion_matrix_heatmap.png)

**Normalized Confusion Matrix Heatmap**

![Traffic — Normalized Confusion Matrix Heatmap](darknet/traffic/visualizations/normalized_confusion_matrix_heatmap.png)

**Per Class F1 Scores**

![Traffic — Per Class F1 Scores](darknet/traffic/visualizations/per_class_f1_scores.png)

**Test Class Distribution**

![Traffic — Test Class Distribution](darknet/traffic/visualizations/test_class_distribution.png)

#### Application classification

**Training Loss Curve**

![Application — Training Loss Curve](darknet/application/visualizations/training_loss_curve.png)

**Accuracy Comparison**

![Application — Accuracy Comparison](darknet/application/visualizations/accuracy_comparison.png)

**Classification Metrics**

![Application — Classification Metrics](darknet/application/visualizations/classification_metrics.png)

**Confusion Matrix Heatmap**

![Application — Confusion Matrix Heatmap](darknet/application/visualizations/confusion_matrix_heatmap.png)

**Normalized Confusion Matrix Heatmap**

![Application — Normalized Confusion Matrix Heatmap](darknet/application/visualizations/normalized_confusion_matrix_heatmap.png)

**Per Class F1 Scores**

![Application — Per Class F1 Scores](darknet/application/visualizations/per_class_f1_scores.png)

**Test Class Distribution**

![Application — Test Class Distribution](darknet/application/visualizations/test_class_distribution.png)

#### Combined classification comparison

![Darknet task comparison](darknet/visualizations/combined_classification_comparison.png)

The tasks share records but predict different labels; the figure is descriptive, not a controlled comparison of model quality.

### 10.4 Darknet Feature Engineering Visualizations (14 Figures)

#### Application Class Distribution

![Application Class Distribution](feature_analysis/visualizations/application_class_distribution.png)

#### Application Combined Top 10 Ranking

![Application Combined Top 10 Ranking](feature_analysis/visualizations/application_combined_top_10_ranking.png)

#### Application MI–RF Rank Comparison

![Application MI–RF Rank Comparison](feature_analysis/visualizations/application_mi_rf_rank_comparison.png)

#### Application Mutual Information Top 10

![Application Mutual Information Top 10](feature_analysis/visualizations/application_mutual_information_top_10.png)

#### Application Random Forest Top 10

![Application Random Forest Top 10](feature_analysis/visualizations/application_random_forest_top_10.png)

#### Application Selected Feature Heatmap

![Application Selected Feature Heatmap](feature_analysis/visualizations/application_selected_feature_heatmap.png)

#### Feature Correlation Heatmap

![Feature Correlation Heatmap](feature_analysis/visualizations/feature_correlation_heatmap.png)

#### Top Correlated Feature Pairs

![Top Correlated Feature Pairs](feature_analysis/visualizations/top_correlated_feature_pairs.png)

#### Traffic Class Distribution

![Traffic Class Distribution](feature_analysis/visualizations/traffic_class_distribution.png)

#### Traffic Combined Top 10 Ranking

![Traffic Combined Top 10 Ranking](feature_analysis/visualizations/traffic_combined_top_10_ranking.png)

#### Traffic MI–RF Rank Comparison

![Traffic MI–RF Rank Comparison](feature_analysis/visualizations/traffic_mi_rf_rank_comparison.png)

#### Traffic Mutual Information Top 10

![Traffic Mutual Information Top 10](feature_analysis/visualizations/traffic_mutual_information_top_10.png)

#### Traffic Random Forest Top 10

![Traffic Random Forest Top 10](feature_analysis/visualizations/traffic_random_forest_top_10.png)

#### Traffic Selected Feature Heatmap

![Traffic Selected Feature Heatmap](feature_analysis/visualizations/traffic_selected_feature_heatmap.png)

## 11. Key Findings

| Class-Level Metric | 1 Epoch | 2 Epochs |
|---|---:|---:|
| Classes with F1 ≥ 90% | 28 | 58 |
| Classes with F1 ≥ 80% | 73 | 103 |
| Classes with F1 below 50% | 5 | 0 |
| Highest Class F1 | 98.80% | 99.20% |
| Lowest Class F1 | 32.48% | 58.40% |

- Test accuracy improved by 7.80 percentage points.
- Classification errors decreased by 39.85% relative to the baseline.
- Class 74 achieved the highest F1-score in the two-epoch run; class 100 had the lowest.
- Validation and test accuracy differed by approximately 0.04 percentage points in each run. This alone does not establish the absence of overfitting.
- The results support the effectiveness of pretrained traffic representations under the tested configurations, with a trade-off between performance and computational cost.

The Darknet experiments extend the workflow to flow-statistics inputs and demonstrate high traffic classification accuracy, with more challenging application-level classification. Macro and weighted F1 should be considered together because of class imbalance.

### Feature engineering findings

- Packet Length Mean and Average Packet Size lead the traffic consensus ranking; destination port and Idle Max lead the application ranking.
- Five shared features describe flow timing, duration and packet rate; the two top-10 lists contain 15 distinct features.
- Selecting 10 features per task reduces dimensionality by 87.34% relative to 79 numerical candidates (84.38% relative to 64 usable features).
- Random Forest validation accuracy reaches 98.57% for traffic and 90.36% for application using all 64 usable features. Reduced-subset predictive performance remains untested.

## 12. Repository Structure

```text
ET-BERT-Encrypted-Traffic-Classification/
├── README.md
├── .gitignore
├── THIRD_PARTY_LICENSES.txt
├── notebooks/
│   ├── ET_BERT_1_Epoch.ipynb
│   ├── ET_BERT_2_Epochs.ipynb
│   ├── Darknet notebook (.ipynb)
│   └── et-bert-darknet-feature-importance-analysis.ipynb
├── feature_analysis/
│   ├── results/ (27 files)
│   └── visualizations/ (14 figures)
├── results/
│   ├── 1_epoch/
│   │   ├── confusion_matrix
│   │   ├── confusion_matrix.csv
│   │   ├── evaluation_accuracy.csv
│   │   ├── experiment_summary.csv
│   │   ├── experiment_summary.json
│   │   ├── normalized_confusion_matrix.csv
│   │   ├── overall_metrics.csv
│   │   ├── per_class_metrics.csv
│   │   ├── training_log.txt
│   │   └── training_loss.csv
│   └── 2_epochs/
│       ├── confusion_matrix
│       ├── confusion_matrix.csv
│       ├── evaluation_accuracy.csv
│       ├── experiment_comparison.csv
│       ├── experiment_summary.csv
│       ├── experiment_summary.json
│       ├── normalized_confusion_matrix.csv
│       ├── overall_metrics.csv
│       ├── per_class_metrics.csv
│       ├── training_log.txt
│       └── training_loss.csv
├── darknet/
│   ├── traffic/ (logs, metrics, mappings, visualizations)
│   ├── application/ (logs, metrics, mappings, visualizations)
│   ├── visualizations/
│   ├── combined_metrics.csv
│   ├── experiment_summary.csv
│   ├── experiment_summary.json
│   ├── artifact_inventory.csv
│   ├── training_configuration.json
│   ├── gpu_benchmark_log.txt
│   └── gpu_benchmark_summary.json
└── visualizations/
    ├── 1_epoch/
    │   ├── accuracy_comparison.png
    │   ├── bottom_10_classes.png
    │   ├── classification_metrics.png
    │   ├── confusion_matrix_heatmap.png
    │   ├── per_class_f1_scores.png
    │   ├── top_10_classes.png
    │   └── training_loss_curve.png
    └── 2_epochs/
        ├── accuracy_comparison.png
        ├── bottom_10_classes.png
        ├── classification_metrics.png
        ├── confusion_matrix_heatmap.png
        ├── experiment_comparison.png
        ├── per_class_f1_scores.png
        ├── top_10_classes.png
        ├── training_loss_curve.png
        └── validation_accuracy_progression.png
```

The result directories contain training logs, raw and normalized confusion matrices, loss and accuracy records, class-level and overall metrics, and experiment summaries. The two-epoch directory additionally includes a comparative metrics CSV.

## 13. Reproducing the Experiment

### Prerequisites for GPU fine-tuning

- Kaggle account
- GPU-enabled notebook environment
- Internet access
- Sufficient GPU quota and storage

### GPU fine-tuning instructions

1. Download the [one-epoch notebook](notebooks/ET_BERT_1_Epoch.ipynb) or [two-epoch notebook](notebooks/ET_BERT_2_Epochs.ipynb).
2. Import the notebook into Kaggle.
3. Enable GPU acceleration, preferably dual Tesla T4 GPUs.
4. Enable internet access.
5. Execute the notebook sections sequentially, or use Save & Run All after checking the available GPU quota and session limits.
6. Allow the dataset and pretrained model to download.
7. Run model fine-tuning and evaluation.
8. Export the generated experimental results.

The training workflow automates original dataset acquisition, preprocessing, model setup and fine-tuning. The evaluation workflow uses the generated training log and confusion matrix to calculate metrics and export visualizations.

### Two-Epoch Artifact Provenance and Reproducibility

The two-epoch training run completed in Kaggle committed Version 5 ([training outputs](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-original-dataset-experiment-2-epochs/output?scriptVersionId=382014289)). Evaluation was performed separately on CPU. The consolidated Kaggle version preserves the original training and evaluation outputs and restores physical artifacts from a private backup. The reconstructed checkpoint loaded successfully; byte-for-byte equivalence was not established. The backup was not used for training.

The published CSV, JSON and PNG files can be inspected without access to the private backup. For a fresh run, the evaluation code automatically prioritizes newly generated files under `/kaggle/working/ET-BERT/results`. No manually attached artifact dataset is required when training completes successfully. The code also supports an archived notebook fallback or an explicit `ET_BERT_ARTIFACT_ROOT` override pointing to a directory containing `results/training_log.txt` and `results/confusion_matrix`. The consolidated notebook has not been independently rerun end to end. Public access was previously checked by the author; availability remains subject to Kaggle permissions.

Original datasets and model weights are not redistributed
in this repository due to their size and separate
distribution considerations.

Exact execution time and numerical results may vary
depending on hardware, software versions, and GPU
operation determinism.

### Darknet artifact provenance and reproduction

The original GPU run completed both training tasks. The [final saved Kaggle Version 5](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-classification?scriptVersionId=382508243) preserves the original training outputs and subsequent CPU evaluation. The training wrapper return statement was corrected after training; the consolidated notebook has not been independently rerun end to end.

For fresh training, enable dual T4 GPUs and internet access and execute the training workflow sequentially. For evaluation only, use the optional artifact recovery cell and Sections 9–10 on CPU. Recovery retrieves the original 13 artifacts from the repository's root `darknet/` directory. CPU evaluation reconstructs aggregate metrics from saved confusion matrices, not fresh model inference.

The two restored Darknet checkpoints matched the original file sizes and CRC32 checksums (traffic: `19D396CF`; application: `ECBC3D5F`). The saved [Kaggle Output tab](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-classification/output?scriptVersionId=382508243) contains both checkpoints, 44 result files and the results ZIP. Public access to this Darknet version has not yet been independently verified. The large model files are not stored in GitHub; the inventory includes their Kaggle-session paths.

### CPU-based feature engineering reproduction

Open the [Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) or import the [GitHub notebook](notebooks/et-bert-darknet-feature-importance-analysis.ipynb), set accelerator to None, enable internet and execute Save & Run All. The author completed a fresh CPU run and verified the saved outputs. The original results archive contains 47 files, including six reduced partition datasets. GitHub contains 41 analytical artifacts (25 CSV tables, one JSON summary, one inventory and 14 PNG figures); the six reduced datasets are intentionally omitted pending redistribution considerations. See the [experiment summary](feature_analysis/results/final_experiment_summary.json) and [artifact inventory](feature_analysis/results/artifact_inventory.csv).

Environment: Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, Matplotlib 3.10 and Seaborn 0.13.2. No GPU or ET-BERT checkpoint is required for this separate analysis.

### Notebook and Result Access

| Experiment | Notebook | Metrics | Figures |
|---|---|---|---|
| Phase 1 | [Notebook](notebooks/ET_BERT_1_Epoch.ipynb) | [Results](results/1_epoch/) | [Visualizations](visualizations/1_epoch/) |
| Phase 2 | [Notebook](notebooks/ET_BERT_2_Epochs.ipynb) | [Results](results/2_epochs/) | [Visualizations](visualizations/2_epochs/) |
| Darknet traffic | [Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-classification?scriptVersionId=382508243) | [Results](darknet/traffic/) | [Figures](darknet/traffic/visualizations/) |
| Darknet feature analysis | [Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-feature-importance-analysis) / [GitHub notebook](notebooks/et-bert-darknet-feature-importance-analysis.ipynb) | [Results](feature_analysis/results/) | [Figures](feature_analysis/visualizations/) |
| Darknet application | [Kaggle notebook](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-darknet-classification?scriptVersionId=382508243) | [Results](darknet/application/) | [Figures](darknet/application/visualizations/) |

The [original Phase 2 Kaggle training run](https://www.kaggle.com/code/iftiahmed2638030050/et-bert-original-dataset-experiment-2-epochs/output?scriptVersionId=382014289) is provided for provenance; access may depend on Kaggle permissions.



The Darknet notebook is also available in the [notebooks directory](notebooks/).

## 14. Independent Contributions

The independent contributions of this project include:

- Reproducible GPU-enabled experimental workflow.
- Automated acquisition of original datasets and weights.
- Dataset size comparison and integrity verification.
- Pretrained checkpoint compatibility analysis.
- Kaggle filesystem compatibility adjustment.
- Independent one-epoch and two-epoch fine-tuning experiments.
- Comparative performance and computational cost analysis.
- Automated extraction of training and evaluation metrics.
- Multiclass confusion matrix analysis.
- Per-class precision, recall, and F1-score analysis.
- Experimental visualization and result export.
- Comprehensive technical documentation.
- Darknet flow-statistics preprocessing, group-aware splitting and hexadecimal encoding.
- Separate traffic and application fine-tuning, artifact integrity checks and CPU-based metric reconstruction.
- Independent CPU-based numerical feature ranking, correlation analysis, Random Forest validation and reduced dataset generation.

The original ET-BERT architecture, pretrained weights,
dataset representations, and classifier implementation
are credited to their respective authors.

## 15. Limitations and Future Work

### Current Limitations

- Fine-tuning was restricted to one and two epochs.
- Epoch count changes the learning-rate scheduling duration, so the comparison is not an isolated test of epoch count alone.
- The consolidated two-epoch notebook has not been independently rerun end to end.
- Evaluation covers two datasets with different input representations and label spaces; no cross-dataset generalization test was performed.
- Darknet exact encoded-input overlap was removed, but capture-level independence was not established.
- Darknet flow-statistics encoding differs from original packet inputs; class imbalance remains.
- Darknet CPU evaluation reconstructs metrics from saved matrices rather than fresh inference.
- The consolidated Darknet notebook has not been independently rerun end to end.
- Only one random seed was evaluated.
- A separate Random Forest validation study is available, but no controlled alternative-model benchmark on identical ET-BERT partitions has been performed.
- Selected top-10 feature subsets have not been evaluated for predictive performance; port-based shortcuts and correlated features remain possible.
- CSTNET class-level analysis uses numerical class identifiers.
- Independent replication has not yet been conducted.

### Feature engineering limitations

Feature importance is dataset-specific and may favor high-cardinality or correlated predictors. Port features may encode dataset-specific shortcuts. Grouping identical raw vectors does not establish capture-level independence. The top-10 subsets have not been evaluated for predictive performance. This is not an explanation of ET-BERT internal feature importance and does not modify or retrain ET-BERT. Future work includes reduced-subset evaluation, permutation importance and cross-dataset validation.

### Planned Future Work

- Conduct a three-epoch fine-tuning experiment.
- Extend the comparison to three epochs and additional random seeds.
- Analyze accuracy and computational cost trade-offs.
- Investigate weaker performing traffic classes.
- Explore additional training configurations.
- Evaluate generalization across other datasets.

### Experimental Roadmap

| Experiment | Status |
|---|---|
| Phase 1: One-Epoch Fine-Tuning | Completed |
| Phase 2: Two-Epoch Fine-Tuning | Completed |
| Comparative Performance Analysis | Completed |
| Darknet traffic classification | Completed |
| Darknet application classification | Completed |
| Darknet feature importance analysis | Completed |
| Reduced-feature predictive evaluation | Future work |
| Three-Epoch Fine-Tuning | Future work |

## 16. References and Attribution

### Original Research Paper

Lin, X., Xiong, G., Gou, G., Li, Z., Shi, J., & Yu, J.
(2022). ET-BERT: A Contextualized Datagram Representation
with Pre-training Transformers for Encrypted Traffic
Classification. Proceedings of the ACM Web Conference
2022, 633–642.

### Resources

- [Original ET-BERT Repository](https://github.com/linwhitehat/ET-BERT)
- [Original Research Paper](https://arxiv.org/abs/2202.06335)
- [Original ET-BERT License](https://github.com/linwhitehat/ET-BERT/blob/main/LICENSE)
- [CIC-Darknet2020 dataset](https://www.unb.ca/cic/datasets/darknet2020.html)
- [Related Experimental Project](https://github.com/anikmajumdar01/Encrypted-Network-Traffic-Classification-ET-BERT)

The original ET-BERT software is distributed under the
MIT License. All original research, architecture, dataset,
and pretrained model contributions belong to their
respective authors.

This repository documents independent fine-tuning, evaluation and classical feature engineering experiments based on the original work.

---

**Author: Ifti Ahmed**
Machine Learning | Deep Learning | Cybersecurity |
Data Analytics | Reproducible Research
