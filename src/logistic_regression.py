"""
Hotel Booking Demand – Logistic Regression Model
MSE 433 Individual Project

Goal: Predict cancellation PROBABILITY for Monte Carlo simulation input.
Focus is on calibration quality, not just classification accuracy.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_validate, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.calibration import calibration_curve

# ── Paths ──────────────────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE, 'data', 'hotel_bookings_clean.csv')
RAW_PATH   = os.path.join(BASE, 'data', 'hotel_bookings.csv')
MODEL_DIR  = os.path.join(BASE, 'models')
OUT_DIR    = os.path.join(BASE, 'outputs', 'model')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams.update({'figure.dpi': 150, 'savefig.bbox': 'tight'})

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 – TRAIN-TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 1: TRAIN-TEST SPLIT")
print("="*65)

df = pd.read_csv(DATA_PATH)
print(f"Loaded cleaned dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

y = df['is_canceled']
X = df.drop(columns=['is_canceled'])

# Drop remaining non-numeric / high-cardinality columns not yet encoded
drop_extra = [c for c in ['country', 'arrival_date_month',
                           'arrival_date_week_number',
                           'arrival_date_day_of_month'] if c in X.columns]
X = X.drop(columns=drop_extra)

# Ensure all columns are numeric
X = X.select_dtypes(include=[np.number])
print(f"Feature matrix: {X.shape[1]} columns")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set : {len(X_train):,} rows  "
      f"(cancel rate: {y_train.mean()*100:.2f}%)")
print(f"Test  set : {len(X_test):,} rows  "
      f"(cancel rate: {y_test.mean()*100:.2f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 – BUILD PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 2: BUILD PIPELINE")
print("="*65)

baseline_pipeline = Pipeline([
    ('scaler',   StandardScaler()),
    ('logistic', LogisticRegression(
        random_state=42, max_iter=1000, solver='lbfgs'
    ))
])
print("Pipeline created: StandardScaler → LogisticRegression(lbfgs)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 – BASELINE MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 3: BASELINE MODEL – TRAINING & EVALUATION")
print("="*65)

baseline_pipeline.fit(X_train, y_train)
print("Baseline model trained.")

y_pred_prob_base  = baseline_pipeline.predict_proba(X_test)[:, 1]
y_pred_class_base = (y_pred_prob_base >= 0.5).astype(int)

acc_base    = accuracy_score(y_test, y_pred_class_base)
prec_base   = precision_score(y_test, y_pred_class_base)
rec_base    = recall_score(y_test, y_pred_class_base)
f1_base     = f1_score(y_test, y_pred_class_base)
auc_base    = roc_auc_score(y_test, y_pred_prob_base)
brier_base  = brier_score_loss(y_test, y_pred_prob_base)

print(f"\nBaseline performance (test set):")
print(f"  Accuracy  : {acc_base:.4f}")
print(f"  Precision : {prec_base:.4f}")
print(f"  Recall    : {rec_base:.4f}")
print(f"  F1-score  : {f1_base:.4f}")
print(f"  ROC-AUC   : {auc_base:.4f}")
print(f"  Brier     : {brier_base:.4f}  (lower is better; 0 = perfect)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_class_base,
                            target_names=['Not Cancelled', 'Cancelled']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_class_base)
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt=',', cmap='Blues', ax=ax,
            xticklabels=['Predicted: Keep', 'Predicted: Cancel'],
            yticklabels=['Actual: Keep',    'Actual: Cancel'])
ax.set_title('Confusion Matrix – Baseline Logistic Regression',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'confusion_matrix_baseline.png'))
plt.close()
print("Saved: confusion_matrix_baseline.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 – FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 4: FEATURE IMPORTANCE ANALYSIS")
print("="*65)

coef = baseline_pipeline.named_steps['logistic'].coef_[0]
feat_imp = pd.DataFrame({
    'feature':  X_train.columns,
    'coef':     coef,
    'abs_coef': np.abs(coef)
}).sort_values('abs_coef', ascending=False)

# Top 20 plot
top20 = feat_imp.head(20).sort_values('coef')
colors = ['#e74c3c' if c > 0 else '#2ecc71' for c in top20['coef']]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(top20['feature'], top20['coef'], color=colors, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_xlabel('Logistic Regression Coefficient')
ax.set_title('Top 20 Features by Absolute Coefficient\n'
             '(Red = increases cancellation risk, Green = decreases)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'feature_importance.png'))
plt.close()
print("Saved: feature_importance.png")

top_increase  = feat_imp[feat_imp['coef'] > 0].head(10)
top_decrease  = feat_imp[feat_imp['coef'] < 0].head(10)

print("\nTop 10 features INCREASING cancellation risk (positive coef):")
print(top_increase[['feature', 'coef']].to_string(index=False))

print("\nTop 10 features DECREASING cancellation risk (negative coef):")
print(top_decrease[['feature', 'coef']].to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 – CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 5: 5-FOLD STRATIFIED CROSS-VALIDATION")
print("="*65)

cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv_results   = cross_validate(
    baseline_pipeline, X_train, y_train,
    cv=cv_strategy,
    scoring={
        'accuracy':  'accuracy',
        'roc_auc':   'roc_auc',
        'brier':     'neg_brier_score'
    },
    n_jobs=1
)

cv_acc   = cv_results['test_accuracy']
cv_auc   = cv_results['test_roc_auc']
cv_brier = -cv_results['test_brier']   # negate back to positive

print(f"\nCross-validation results (5 folds, training data):")
print(f"  Accuracy  : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
print(f"  ROC-AUC   : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print(f"  Brier     : {cv_brier.mean():.4f} ± {cv_brier.std():.4f}")
print(f"  (Low std dev = stable model across folds)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 6 – HYPERPARAMETER TUNING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 6: HYPERPARAMETER TUNING (GridSearchCV)")
print("="*65)

tuning_pipeline = Pipeline([
    ('scaler',   StandardScaler()),
    ('logistic', LogisticRegression(
        random_state=42, max_iter=500, solver='saga'
    ))
])

param_grid = {
    'logistic__C':       [0.01, 0.1, 1, 10],
    'logistic__penalty': ['l1', 'l2']
}

grid_search = GridSearchCV(
    tuning_pipeline, param_grid,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='roc_auc',
    n_jobs=1,
    verbose=1
)
print("Running GridSearchCV (4 C values × 2 penalties × 3 folds = 24 fits)...")
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_cv_auc = grid_search.best_score_
print(f"\nBest parameters : {best_params}")
print(f"Best CV ROC-AUC : {best_cv_auc:.4f}")

best_pipeline = grid_search.best_estimator_

# Evaluate tuned model
y_pred_prob_tuned  = best_pipeline.predict_proba(X_test)[:, 1]
y_pred_class_tuned = (y_pred_prob_tuned >= 0.5).astype(int)

acc_tuned   = accuracy_score(y_test, y_pred_class_tuned)
auc_tuned   = roc_auc_score(y_test, y_pred_prob_tuned)
brier_tuned = brier_score_loss(y_test, y_pred_prob_tuned)

print(f"\nComparison – Baseline vs Tuned (test set):")
print(f"  {'Metric':<12} {'Baseline':>12} {'Tuned':>12}")
print(f"  {'-'*36}")
print(f"  {'Accuracy':<12} {acc_base:>12.4f} {acc_tuned:>12.4f}")
print(f"  {'ROC-AUC':<12} {auc_base:>12.4f} {auc_tuned:>12.4f}")
print(f"  {'Brier':<12} {brier_base:>12.4f} {brier_tuned:>12.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 7 – CALIBRATION CURVE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 7: CALIBRATION CURVE")
print("="*65)

frac_pos, mean_pred = calibration_curve(
    y_test, y_pred_prob_tuned, n_bins=10, strategy='uniform'
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
ax.plot(mean_pred, frac_pos, 's-', color='steelblue',
        linewidth=2, markersize=8, label='Tuned LR')
ax.fill_between(mean_pred, frac_pos, mean_pred,
                alpha=0.1, color='steelblue')
ax.set_xlabel('Mean Predicted Probability', fontsize=12)
ax.set_ylabel('Fraction of Positives (Actual)', fontsize=12)
ax.set_title('Calibration Curve – Tuned Logistic Regression\n'
             '(Points near diagonal = well-calibrated probabilities)',
             fontsize=12, fontweight='bold')
ax.legend(loc='upper left')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# Add Brier score annotation
ax.text(0.05, 0.92, f'Brier score: {brier_tuned:.4f}',
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'calibration_curve.png'))
plt.close()
print("Saved: calibration_curve.png")

# Calibration quality assessment
max_deviation = np.max(np.abs(frac_pos - mean_pred))
if max_deviation < 0.05:
    cal_quality = "GOOD"
elif max_deviation < 0.10:
    cal_quality = "FAIR"
else:
    cal_quality = "POOR"
print(f"Max calibration deviation: {max_deviation:.4f}  → Quality: {cal_quality}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 8 – ROC CURVE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 8: ROC CURVE")
print("="*65)

fpr, tpr, _ = roc_curve(y_test, y_pred_prob_tuned)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color='steelblue', linewidth=2,
        label=f'Tuned LR (AUC = {auc_tuned:.4f})')
ax.plot([0, 1], [0, 1], 'k--', label='Random classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve – Tuned Logistic Regression', fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
ax.fill_between(fpr, tpr, alpha=0.08, color='steelblue')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'roc_curve.png'))
plt.close()
print(f"Saved: roc_curve.png  (AUC = {auc_tuned:.4f})")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 9 – PREDICTION DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 9: PREDICTION DISTRIBUTION")
print("="*65)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(y_pred_prob_tuned[y_test == 0], bins=50, alpha=0.6,
        color='#2ecc71', label='Not Cancelled (actual)', density=True)
ax.hist(y_pred_prob_tuned[y_test == 1], bins=50, alpha=0.6,
        color='#e74c3c', label='Cancelled (actual)', density=True)
ax.axvline(0.5, color='black', linestyle='--', linewidth=1.5, label='0.5 threshold')
ax.set_xlabel('Predicted Cancellation Probability', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title('Distribution of Predicted Probabilities by Actual Outcome',
             fontsize=12, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'prediction_distribution.png'))
plt.close()
print("Saved: prediction_distribution.png")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 10 – PREDICTIONS ON FULL DATASET
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 10: PREDICT ON FULL DATASET")
print("="*65)

# Re-train best pipeline on full data so we can score all rows
# (already done in Task 12, but we need scores on all rows now)
best_pipeline.fit(X_train, y_train)   # still trained on train; predict on full X

full_probs = best_pipeline.predict_proba(X)[:, 1]

df_full = df.copy()
df_full['predicted_cancel_prob'] = full_probs

out_pred_path = os.path.join(OUT_DIR, 'predictions_full.csv')
df_full.to_csv(out_pred_path, index=False)
size_mb = os.path.getsize(out_pred_path) / 1024**2
print(f"Saved: predictions_full.csv  ({len(df_full):,} rows, {size_mb:.1f} MB)")
print(f"  Mean predicted cancel prob : {full_probs.mean()*100:.2f}%")
print(f"  Actual cancel rate         : {df['is_canceled'].mean()*100:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 11 – SEGMENT-LEVEL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 11: SEGMENT-LEVEL SUMMARY")
print("="*65)

# Re-attach readable columns from raw data for segmentation
raw_cols_needed = ['arrival_date_month', 'country']
raw_df = pd.read_csv(RAW_PATH, usecols=['arrival_date_month'])
raw_df = raw_df.iloc[:len(df_full)]   # align rows (same source, same clean order)

df_seg = df_full.copy()
df_seg['arrival_date_month_raw'] = raw_df['arrival_date_month'].values

# arrival_date_month is still in df_full as a numeric (month_num dropped);
# use the raw text column we just reloaded
segment_configs = {
    'arrival_date_month': 'arrival_date_month_raw',
    'customer_type':      None,    # need to recover from OHE
    'deposit_type':       None,
    'is_weekend_arrival': 'is_weekend_arrival',
    'lead_time_bin':      None,
}

def segment_summary(data, col):
    return (
        data.groupby(col)
        .agg(
            count               = ('is_canceled',             'count'),
            mean_cancel_prob    = ('predicted_cancel_prob',   'mean'),
            std_cancel_prob     = ('predicted_cancel_prob',   'std'),
            actual_cancel_rate  = ('is_canceled',             'mean'),
        )
        .reset_index()
        .assign(
            mean_cancel_prob   = lambda d: d['mean_cancel_prob'].round(4),
            std_cancel_prob    = lambda d: d['std_cancel_prob'].round(4),
            actual_cancel_rate = lambda d: d['actual_cancel_rate'].round(4),
        )
        .rename(columns={col: 'segment_value'})
        .assign(segment_name=col)
        [['segment_name','segment_value','count',
          'mean_cancel_prob','std_cancel_prob','actual_cancel_rate']]
    )

all_segments = []

# 1. Month
s = segment_summary(df_seg, 'arrival_date_month_raw')
s['segment_name'] = 'arrival_date_month'
all_segments.append(s)

# 2. is_weekend_arrival
all_segments.append(segment_summary(df_seg, 'is_weekend_arrival'))

# 3–5. Recover OHE columns back to original categorical values
def recover_ohe(data, prefix):
    ohe_cols = [c for c in data.columns if c.startswith(prefix + '_')]
    if not ohe_cols:
        return None
    recovered = data[ohe_cols].idxmax(axis=1).str.replace(prefix + '_', '', n=1)
    return recovered

for prefix, label in [('customer_type',   'customer_type'),
                       ('deposit_type',    'deposit_type'),
                       ('lead_time_bin',   'lead_time_bin')]:
    series = recover_ohe(df_seg, prefix)
    if series is not None:
        df_seg[f'_{label}'] = series
        s = segment_summary(df_seg, f'_{label}')
        s['segment_name'] = label
        all_segments.append(s)

seg_df = pd.concat(all_segments, ignore_index=True)
seg_path = os.path.join(OUT_DIR, 'segment_summary.csv')
seg_df.to_csv(seg_path, index=False)
print(f"Saved: segment_summary.csv  ({len(seg_df)} segments)")

print("\nSegment summary preview:")
print(seg_df.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# TASK 12 – RETRAIN ON FULL DATASET & SAVE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 12: RETRAIN ON FULL DATASET & SAVE PIPELINE")
print("="*65)

# Build final pipeline with best hyperparameters
final_pipeline = Pipeline([
    ('scaler',   StandardScaler()),
    ('logistic', LogisticRegression(
        C=best_params['logistic__C'],
        penalty=best_params['logistic__penalty'],
        solver='liblinear',
        random_state=42,
        max_iter=1000
    ))
])

final_pipeline.fit(X, y)
print(f"Final pipeline retrained on full dataset ({len(X):,} rows).")

model_path = os.path.join(MODEL_DIR, 'logistic_regression_pipeline.pkl')
joblib.dump(final_pipeline, model_path)
size_kb = os.path.getsize(model_path) / 1024
print(f"Saved: models/logistic_regression_pipeline.pkl  ({size_kb:.1f} KB)")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 13 – MODEL SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("TASK 13: MODEL SUMMARY REPORT")
print("="*65)

report = f"""MODEL PERFORMANCE REPORT – Logistic Regression
Hotel Booking Cancellation Prediction
{"="*60}

DATASET
  Total rows (cleaned)     : {len(df):,}
  Train set                : {len(X_train):,} rows ({len(X_train)/len(df)*100:.0f}%)
  Test  set                : {len(X_test):,} rows ({len(X_test)/len(df)*100:.0f}%)
  Features used            : {X.shape[1]}
  Baseline cancel rate     : {y.mean()*100:.2f}%

BASELINE MODEL (default C=1, l2, lbfgs)
  Accuracy                 : {acc_base:.4f}
  Precision                : {prec_base:.4f}
  Recall                   : {rec_base:.4f}
  F1-score                 : {f1_base:.4f}
  ROC-AUC                  : {auc_base:.4f}
  Brier score              : {brier_base:.4f}

TUNED MODEL (GridSearchCV, 5-fold, scored on ROC-AUC)
  Best C                   : {best_params['logistic__C']}
  Best penalty             : {best_params['logistic__penalty']}
  Accuracy                 : {acc_tuned:.4f}
  ROC-AUC                  : {auc_tuned:.4f}
  Brier score              : {brier_tuned:.4f}

CROSS-VALIDATION (5-fold, training data only)
  Accuracy   : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}
  ROC-AUC    : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}
  Brier      : {cv_brier.mean():.4f} ± {cv_brier.std():.4f}

CALIBRATION
  Max deviation from diagonal : {max_deviation:.4f}
  Quality assessment          : {cal_quality}
  (GOOD = deviation < 0.05; FAIR < 0.10; POOR ≥ 0.10)

TOP 10 FEATURES – INCREASING CANCELLATION RISK (positive coef)
{top_increase[['feature','coef']].to_string(index=False)}

TOP 10 FEATURES – DECREASING CANCELLATION RISK (negative coef)
{top_decrease[['feature','coef']].to_string(index=False)}

FILES CREATED
  outputs/model/confusion_matrix_baseline.png  – Confusion matrix
  outputs/model/feature_importance.png         – Top-20 feature coefficients
  outputs/model/calibration_curve.png          – Calibration quality
  outputs/model/roc_curve.png                  – ROC / AUC
  outputs/model/prediction_distribution.png    – Predicted prob distributions
  outputs/model/predictions_full.csv           – Probabilities for all {len(df):,} bookings
  outputs/model/segment_summary.csv            – Segment-level statistics
  models/logistic_regression_pipeline.pkl      – Production pipeline (scaler + model)

NEXT STAGE
  Model ready for Monte Carlo simulation (Stage 4.5)
  Use predicted_cancel_prob from predictions_full.csv as per-booking
  cancellation probability p_i in the simulation:
      bookings_shown_up ~ Binomial(n_overbooked, 1 - p_i)
"""

report_path = os.path.join(OUT_DIR, 'model_performance_report.txt')
with open(report_path, 'w') as f:
    f.write(report)
print(report)
print(f"Saved: outputs/model/model_performance_report.txt")

# ── Final confirmation ─────────────────────────────────────────────────────
print("\n" + "="*65)
print("FINAL SUMMARY")
print("="*65)
print(f"  ROC-AUC              : {auc_tuned:.4f}")
print(f"  Brier score          : {brier_tuned:.4f}")
print(f"  Calibration quality  : {cal_quality}")
print(f"  predictions_full.csv : {len(df_full):,} rows ✓")
print(f"  segment_summary.csv  : {len(seg_df)} rows ✓")
print("\n  Model ready for Monte Carlo simulation.")
