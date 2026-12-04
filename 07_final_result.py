# ================================================================
# DERMAVISION - MODULE 07
# FINAL RESULTS, PLOTS AND TABLES
#
# Purpose:
#   Generate final project plots and summary tables from the
#   already completed Module 04 evaluation and Module 05 Grad-CAM.
#
# IMPORTANT:
#   - NO TRAINING
#   - NO MODEL MODIFICATION
#   - NO NEW PREDICTION
#   - Uses saved evaluation results
#   - Uses saved Grad-CAM results
#
# ================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_DIR = r"D:\final project\DermaVision"

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

EVALUATION_DIR = os.path.join(
    RESULTS_DIR,
    "evaluation"
)

GRADCAM_DIR = os.path.join(
    RESULTS_DIR,
    "gradcam"
)

FINAL_DIR = os.path.join(
    RESULTS_DIR,
    "final_results"
)

os.makedirs(
    FINAL_DIR,
    exist_ok=True
)


# ================================================================
# CLASS INFORMATION
# ================================================================

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_LABELS = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}


# ================================================================
# HEADER
# ================================================================

print("=" * 75)
print("DERMAVISION - MODULE 07")
print("FINAL RESULTS, PLOTS AND TABLES")
print("=" * 75)

print()
print("Project directory:")
print(PROJECT_DIR)

print()
print("Evaluation directory:")
print(EVALUATION_DIR)

print()
print("Grad-CAM directory:")
print(GRADCAM_DIR)

print()
print("Final results directory:")
print(FINAL_DIR)


# ================================================================
# CHECK REQUIRED FILES
# ================================================================

print()
print("[1] Checking saved results...")


METRICS_FILE = os.path.join(
    EVALUATION_DIR,
    "test_metrics.csv"
)

REPORT_FILE = os.path.join(
    EVALUATION_DIR,
    "classification_report.csv"
)

CM_FILE = os.path.join(
    EVALUATION_DIR,
    "confusion_matrix.csv"
)

PREDICTIONS_FILE = os.path.join(
    EVALUATION_DIR,
    "test_predictions.csv"
)

GRADCAM_FILE = os.path.join(
    GRADCAM_DIR,
    "gradcam_results.csv"
)


required_files = {
    "Test metrics": METRICS_FILE,
    "Classification report": REPORT_FILE,
    "Confusion matrix": CM_FILE,
    "Test predictions": PREDICTIONS_FILE,
    "Grad-CAM results": GRADCAM_FILE
}


for name, path in required_files.items():

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\n{name} not found:\n{path}"
        )

    print(
        f"✓ {name} found."
    )


# ================================================================
# LOAD SAVED RESULTS
# ================================================================

print()
print("[2] Loading saved evaluation results...")


metrics_df = pd.read_csv(
    METRICS_FILE
)

report_df = pd.read_csv(
    REPORT_FILE,
    index_col=0
)

cm_df = pd.read_csv(
    CM_FILE,
    index_col=0
)

predictions_df = pd.read_csv(
    PREDICTIONS_FILE
)

gradcam_df = pd.read_csv(
    GRADCAM_FILE
)


print("✓ Evaluation results loaded.")
print("✓ Grad-CAM results loaded.")


# ================================================================
# DISPLAY BASIC INFORMATION
# ================================================================

print()
print("[3] Result information")
print("-" * 75)

print(
    "Evaluation records:",
    len(predictions_df)
)

print(
    "Grad-CAM records:",
    len(gradcam_df)
)


# ================================================================
# EXTRACT METRICS
# ================================================================

def get_metric(
    dataframe,
    metric_name
):

    rows = dataframe[
        dataframe["metric"]
        .astype(str)
        .str.lower()
        ==
        metric_name.lower()
    ]

    if len(rows) == 0:

        return np.nan

    return float(
        rows.iloc[0]["value"]
    )


test_accuracy = get_metric(
    metrics_df,
    "Test Accuracy"
)

test_loss = get_metric(
    metrics_df,
    "Test Loss"
)

test_accuracy_percentage = (
    test_accuracy * 100
    if not np.isnan(test_accuracy)
    else np.nan
)


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

print()
print("[4] Extracting classification results...")
print("-" * 75)


class_rows = []

for class_name in CLASS_NAMES:

    if class_name not in report_df.index:

        continue

    precision = float(
        report_df.loc[
            class_name,
            "precision"
        ]
    )

    recall = float(
        report_df.loc[
            class_name,
            "recall"
        ]
    )

    f1 = float(
        report_df.loc[
            class_name,
            "f1-score"
        ]
    )

    support = int(
        report_df.loc[
            class_name,
            "support"
        ]
    )

    class_rows.append(
        {
            "Class": class_name,
            "Disease": CLASS_LABELS[class_name],
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support
        }
    )


class_results_df = pd.DataFrame(
    class_rows
)


# ================================================================
# PRINT CLASS TABLE
# ================================================================

print()

print(
    class_results_df[
        [
            "Class",
            "Precision",
            "Recall",
            "F1-Score",
            "Support"
        ]
    ].to_string(
        index=False
    )
)


# ================================================================
# SAVE FINAL CLASS TABLE
# ================================================================

final_class_table = os.path.join(
    FINAL_DIR,
    "final_class_performance.csv"
)

class_results_df.to_csv(
    final_class_table,
    index=False
)

print()
print(
    "✓ Final class performance table saved:"
)

print(
    final_class_table
)


# ================================================================
# OVERALL SUMMARY TABLE
# ================================================================

print()
print("[5] Creating overall summary table...")
print("-" * 75)


macro_f1 = np.nan

weighted_f1 = np.nan


if "macro avg" in report_df.index:

    macro_f1 = float(
        report_df.loc[
            "macro avg",
            "f1-score"
        ]
    )


if "weighted avg" in report_df.index:

    weighted_f1 = float(
        report_df.loc[
            "weighted avg",
            "f1-score"
        ]
    )


overall_summary_df = pd.DataFrame(
    {
        "Metric": [
            "Test Images",
            "Test Loss",
            "Test Accuracy",
            "Test Accuracy (%)",
            "Macro F1",
            "Weighted F1"
        ],

        "Value": [
            len(predictions_df),
            test_loss,
            test_accuracy,
            test_accuracy_percentage,
            macro_f1,
            weighted_f1
        ]
    }
)


print(
    overall_summary_df.to_string(
        index=False
    )
)


overall_summary_file = os.path.join(
    FINAL_DIR,
    "final_overall_summary.csv"
)

overall_summary_df.to_csv(
    overall_summary_file,
    index=False
)


print()
print(
    "✓ Overall summary saved:"
)

print(
    overall_summary_file
)


# ================================================================
# MELANOMA RESULTS
# ================================================================

print()
print("[6] Extracting melanoma performance...")
print("-" * 75)


mel_precision = float(
    report_df.loc[
        "mel",
        "precision"
    ]
)

mel_recall = float(
    report_df.loc[
        "mel",
        "recall"
    ]
)

mel_f1 = float(
    report_df.loc[
        "mel",
        "f1-score"
    ]
)

mel_support = int(
    report_df.loc[
        "mel",
        "support"
    ]
)


# ================================================================
# MELANOMA TP / FN / FP
# ================================================================

true_labels = predictions_df[
    "true_class"
].astype(str)

predicted_labels = predictions_df[
    "predicted_class"
].astype(str)


mel_true = (
    true_labels == "mel"
)

mel_pred = (
    predicted_labels == "mel"
)


mel_tp = int(
    np.sum(
        mel_true
        &
        mel_pred
    )
)


mel_fn = int(
    np.sum(
        mel_true
        &
        ~mel_pred
    )
)


mel_fp = int(
    np.sum(
        ~mel_true
        &
        mel_pred
    )
)


mel_tn = int(
    np.sum(
        ~mel_true
        &
        ~mel_pred
    )
)


print(
    f"Melanoma precision : {mel_precision:.4f}"
)

print(
    f"Melanoma recall    : {mel_recall:.4f}"
)

print(
    f"Melanoma F1        : {mel_f1:.4f}"
)

print(
    f"Melanoma support   : {mel_support}"
)

print(
    f"True positives     : {mel_tp}"
)

print(
    f"False negatives    : {mel_fn}"
)

print(
    f"False positives    : {mel_fp}"
)

print(
    f"True negatives     : {mel_tn}"
)


melanoma_summary_df = pd.DataFrame(
    {
        "Metric": [
            "Precision",
            "Recall",
            "F1-Score",
            "Support",
            "True Positive",
            "False Negative",
            "False Positive",
            "True Negative"
        ],

        "Value": [
            mel_precision,
            mel_recall,
            mel_f1,
            mel_support,
            mel_tp,
            mel_fn,
            mel_fp,
            mel_tn
        ]
    }
)


melanoma_file = os.path.join(
    FINAL_DIR,
    "melanoma_performance.csv"
)

melanoma_summary_df.to_csv(
    melanoma_file,
    index=False
)


print()
print(
    "✓ Melanoma performance table saved:"
)

print(
    melanoma_file
)


# ================================================================
# PLOT 1
# OVERALL ACCURACY
# ================================================================

print()
print("[7] Creating overall accuracy plot...")


correct_predictions = int(
    np.sum(
        predictions_df[
            "correct"
        ]
    )
)

wrong_predictions = (
    len(predictions_df)
    -
    correct_predictions
)


plt.figure(
    figsize=(7, 5)
)


plt.bar(
    [
        "Correct",
        "Wrong"
    ],
    [
        correct_predictions,
        wrong_predictions
    ]
)


plt.ylabel(
    "Number of Images"
)

plt.xlabel(
    "Prediction Result"
)

plt.title(
    "DermaVision Test Prediction Results"
)


for index, value in enumerate(
    [
        correct_predictions,
        wrong_predictions
    ]
):

    plt.text(
        index,
        value + max(
            len(predictions_df) * 0.01,
            1
        ),
        str(value),
        ha="center"
    )


plt.tight_layout()


accuracy_plot = os.path.join(
    FINAL_DIR,
    "overall_prediction_results.png"
)


plt.savefig(
    accuracy_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Accuracy plot saved:"
)

print(
    accuracy_plot
)


# ================================================================
# PLOT 2
# CLASS-WISE F1 SCORE
# ================================================================

print()
print("[8] Creating class-wise F1-score plot...")


plt.figure(
    figsize=(9, 6)
)


bars = plt.bar(
    class_results_df["Class"],
    class_results_df["F1-Score"]
)


plt.xlabel(
    "Disease Class"
)

plt.ylabel(
    "F1-Score"
)

plt.title(
    "DermaVision Class-wise F1-Score"
)

plt.ylim(
    0,
    1
)


for bar, value in zip(
    bars,
    class_results_df["F1-Score"]
):

    plt.text(
        bar.get_x()
        +
        bar.get_width()
        /
        2,

        value + 0.02,

        f"{value:.3f}",

        ha="center"
    )


plt.tight_layout()


f1_plot = os.path.join(
    FINAL_DIR,
    "classwise_f1_score.png"
)


plt.savefig(
    f1_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Class-wise F1 plot saved:"
)

print(
    f1_plot
)


# ================================================================
# PLOT 3
# PRECISION / RECALL / F1
# ================================================================

print()
print("[9] Creating precision-recall-F1 comparison...")


x = np.arange(
    len(class_results_df)
)

width = 0.25


plt.figure(
    figsize=(11, 6)
)


plt.bar(
    x - width,
    class_results_df[
        "Precision"
    ],
    width,
    label="Precision"
)


plt.bar(
    x,
    class_results_df[
        "Recall"
    ],
    width,
    label="Recall"
)


plt.bar(
    x + width,
    class_results_df[
        "F1-Score"
    ],
    width,
    label="F1-Score"
)


plt.xticks(
    x,
    class_results_df["Class"]
)

plt.xlabel(
    "Disease Class"
)

plt.ylabel(
    "Score"
)

plt.title(
    "DermaVision Class-wise Performance"
)

plt.ylim(
    0,
    1
)

plt.legend()


plt.tight_layout()


performance_plot = os.path.join(
    FINAL_DIR,
    "classwise_precision_recall_f1.png"
)


plt.savefig(
    performance_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Performance comparison saved:"
)

print(
    performance_plot
)


# ================================================================
# PLOT 4
# CONFUSION MATRIX
# ================================================================

print()
print("[10] Creating final confusion matrix...")


cm = cm_df.values.astype(
    int
)


plt.figure(
    figsize=(9, 8)
)


plt.imshow(
    cm,
    interpolation="nearest"
)


plt.title(
    "DermaVision Confusion Matrix"
)


plt.colorbar()


plt.xticks(
    range(
        len(CLASS_NAMES)
    ),
    CLASS_NAMES,
    rotation=45
)


plt.yticks(
    range(
        len(CLASS_NAMES)
    ),
    CLASS_NAMES
)


plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)


threshold = (
    cm.max()
    /
    2.0
)


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > threshold
                else "black"
            )
        )


plt.tight_layout()


final_cm_plot = os.path.join(
    FINAL_DIR,
    "final_confusion_matrix.png"
)


plt.savefig(
    final_cm_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Final confusion matrix saved:"
)

print(
    final_cm_plot
)


# ================================================================
# PLOT 5
# CLASS SUPPORT / TEST DISTRIBUTION
# ================================================================

print()
print("[11] Creating test class distribution plot...")


plt.figure(
    figsize=(9, 6)
)


bars = plt.bar(
    class_results_df["Class"],
    class_results_df["Support"]
)


plt.xlabel(
    "Disease Class"
)

plt.ylabel(
    "Number of Test Images"
)

plt.title(
    "DermaVision Test Dataset Distribution"
)


for bar, value in zip(
    bars,
    class_results_df["Support"]
):

    plt.text(
        bar.get_x()
        +
        bar.get_width()
        /
        2,

        value
        +
        max(
            class_results_df[
                "Support"
            ]
        )
        *
        0.01,

        str(value),

        ha="center"
    )


plt.tight_layout()


distribution_plot = os.path.join(
    FINAL_DIR,
    "test_class_distribution.png"
)


plt.savefig(
    distribution_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Distribution plot saved:"
)

print(
    distribution_plot
)


# ================================================================
# GRAD-CAM SUMMARY
# ================================================================

print()
print("[12] Processing Grad-CAM summary...")
print("-" * 75)


gradcam_processed = len(
    gradcam_df
)


gradcam_correct = int(
    gradcam_df[
        "correct"
    ].sum()
)


gradcam_wrong = (
    gradcam_processed
    -
    gradcam_correct
)


gradcam_accuracy = (
    gradcam_correct
    /
    gradcam_processed
    if gradcam_processed > 0
    else np.nan
)


print(
    "Grad-CAM images processed:",
    gradcam_processed
)

print(
    "Grad-CAM correct:",
    gradcam_correct
)

print(
    "Grad-CAM wrong:",
    gradcam_wrong
)

print(
    "Grad-CAM processed accuracy:",
    f"{gradcam_accuracy * 100:.2f}%"
)


gradcam_summary_df = pd.DataFrame(
    {
        "Metric": [
            "Grad-CAM Images Processed",
            "Correct Predictions",
            "Wrong Predictions",
            "Processed Accuracy (%)"
        ],

        "Value": [
            gradcam_processed,
            gradcam_correct,
            gradcam_wrong,
            gradcam_accuracy * 100
        ]
    }
)


gradcam_summary_file = os.path.join(
    FINAL_DIR,
    "gradcam_summary.csv"
)


gradcam_summary_df.to_csv(
    gradcam_summary_file,
    index=False
)


print()
print(
    "✓ Grad-CAM summary saved:"
)

print(
    gradcam_summary_file
)


# ================================================================
# PLOT 6
# GRAD-CAM PREDICTION RESULTS
# ================================================================

print()
print("[13] Creating Grad-CAM prediction plot...")


plt.figure(
    figsize=(7, 5)
)


plt.bar(
    [
        "Correct",
        "Wrong"
    ],
    [
        gradcam_correct,
        gradcam_wrong
    ]
)


plt.xlabel(
    "Grad-CAM Prediction"
)

plt.ylabel(
    "Number of Images"
)

plt.title(
    "Grad-CAM Processed Image Results"
)


for index, value in enumerate(
    [
        gradcam_correct,
        gradcam_wrong
    ]
):

    plt.text(
        index,
        value
        +
        max(
            gradcam_processed * 0.01,
            1
        ),
        str(value),
        ha="center"
    )


plt.tight_layout()


gradcam_plot = os.path.join(
    FINAL_DIR,
    "gradcam_prediction_results.png"
)


plt.savefig(
    gradcam_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Grad-CAM prediction plot saved:"
)

print(
    gradcam_plot
)


# ================================================================
# PLOT 7
# PREDICTION DISTRIBUTION
# ================================================================

print()
print("[14] Creating prediction distribution plot...")


prediction_distribution = (
    predictions_df[
        "predicted_class"
    ]
    .value_counts()
    .reindex(
        CLASS_NAMES,
        fill_value=0
    )
)


plt.figure(
    figsize=(9, 6)
)


bars = plt.bar(
    CLASS_NAMES,
    prediction_distribution.values
)


plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Number of Images"
)

plt.title(
    "DermaVision Predicted Class Distribution"
)


for bar, value in zip(
    bars,
    prediction_distribution.values
):

    plt.text(
        bar.get_x()
        +
        bar.get_width()
        /
        2,

        value
        +
        max(
            prediction_distribution.values
        )
        *
        0.01,

        str(value),

        ha="center"
    )


plt.tight_layout()


prediction_distribution_plot = os.path.join(
    FINAL_DIR,
    "predicted_class_distribution.png"
)


plt.savefig(
    prediction_distribution_plot,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "✓ Prediction distribution saved:"
)

print(
    prediction_distribution_plot
)


# ================================================================
# FINAL RESULT TABLE
# ================================================================

print()
print("[15] Creating final project result table...")
print("-" * 75)


final_result_df = pd.DataFrame(
    {
        "Parameter": [

            "Model",

            "Architecture",

            "Test Images",

            "Test Accuracy",

            "Test Loss",

            "Macro F1",

            "Weighted F1",

            "Melanoma Precision",

            "Melanoma Recall",

            "Melanoma F1",

            "Grad-CAM Images",

            "Grad-CAM Accuracy"

        ],

        "Result": [

            "EfficientNetB0",

            "EfficientNetB0 Balanced + Focal Loss",

            len(predictions_df),

            f"{test_accuracy_percentage:.2f}%",

            f"{test_loss:.6f}",

            f"{macro_f1:.4f}",

            f"{weighted_f1:.4f}",

            f"{mel_precision:.4f}",

            f"{mel_recall:.4f}",

            f"{mel_f1:.4f}",

            gradcam_processed,

            f"{gradcam_accuracy * 100:.2f}%"

        ]
    }
)


print(
    final_result_df.to_string(
        index=False
    )
)


final_result_file = os.path.join(
    FINAL_DIR,
    "final_project_results.csv"
)


final_result_df.to_csv(
    final_result_file,
    index=False
)


print()
print(
    "✓ Final project result table saved:"
)

print(
    final_result_file
)


# ================================================================
# FINAL CONSOLE SUMMARY
# ================================================================

print()
print("=" * 75)
print("DERMAVISION FINAL RESULTS")
print("=" * 75)


print()
print(
    "MODEL"
)

print(
    "EfficientNetB0 Balanced + Focal Loss"
)


print()
print(
    "TEST SET"
)

print(
    f"Images       : {len(predictions_df)}"
)

print(
    f"Accuracy     : {test_accuracy_percentage:.2f}%"
)

print(
    f"Test Loss    : {test_loss:.6f}"
)

print(
    f"Macro F1     : {macro_f1:.4f}"
)

print(
    f"Weighted F1  : {weighted_f1:.4f}"
)


print()
print(
    "MELANOMA"
)

print(
    f"Precision    : {mel_precision:.4f}"
)

print(
    f"Recall       : {mel_recall:.4f}"
)

print(
    f"F1-Score     : {mel_f1:.4f}"
)

print(
    f"TP           : {mel_tp}"
)

print(
    f"FN           : {mel_fn}"
)

print(
    f"FP           : {mel_fp}"
)


print()
print(
    "GRAD-CAM"
)

print(
    f"Images       : {gradcam_processed}"
)

print(
    f"Correct      : {gradcam_correct}"
)

print(
    f"Wrong        : {gradcam_wrong}"
)

print(
    f"Accuracy     : {gradcam_accuracy * 100:.2f}%"
)


# ================================================================
# SAVED FILES
# ================================================================

print()
print("=" * 75)
print("FINAL OUTPUT FILES")
print("=" * 75)


print()
print("1. Overall summary:")
print(
    overall_summary_file
)


print()
print("2. Class performance:")
print(
    final_class_table
)


print()
print("3. Melanoma performance:")
print(
    melanoma_file
)


print()
print("4. Final project results:")
print(
    final_result_file
)


print()
print("5. Overall prediction plot:")
print(
    accuracy_plot
)


print()
print("6. Class-wise F1 plot:")
print(
    f1_plot
)


print()
print("7. Precision / Recall / F1 plot:")
print(
    performance_plot
)


print()
print("8. Final confusion matrix:")
print(
    final_cm_plot
)


print()
print("9. Test class distribution:")
print(
    distribution_plot
)


print()
print("10. Grad-CAM summary:")
print(
    gradcam_summary_file
)


print()
print("11. Grad-CAM prediction plot:")
print(
    gradcam_plot
)


print()
print("12. Predicted class distribution:")
print(
    prediction_distribution_plot
)


# ================================================================
# COMPLETION
# ================================================================

print()
print("=" * 75)

print(
    "DERMAVISION MODULE 07 FINISHED"
)

print("=" * 75)

print()
print(
    "Final results generated successfully."
)

print()
print(
    "No training was performed."
)

print(
    "No model was modified."
)

print(
    "No new prediction was performed."
)

print()
print(
    "All final plots and tables are available in:"
)

print(
    FINAL_DIR
)

print()
print("=" * 75)