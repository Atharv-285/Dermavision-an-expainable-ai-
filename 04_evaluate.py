# ============================================================
# DERMAVISION
# MODULE 04: MODEL EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    log_loss
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\final project\DermaVision"

SPLIT_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "splits"
)

EVAL_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "evaluation"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "model",
    "efficientnetb0_balanced_best.keras"
)

os.makedirs(
    EVAL_DIR,
    exist_ok=True
)


# ============================================================
# PARAMETERS
# ============================================================

IMG_SIZE = (
    224,
    224
)

BATCH_SIZE = 32

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DERMAVISION - MODULE 04")
print("FINAL MODEL EVALUATION")
print("=" * 70)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        "Trained model not found. "
        "Run 03_train.py first."
    )


# ============================================================
# CHECK TEST CSV
# ============================================================

test_path = os.path.join(
    SPLIT_DIR,
    "test.csv"
)

if not os.path.exists(test_path):

    raise FileNotFoundError(
        "Test CSV not found:\n"
        + test_path
    )


# ============================================================
# LOAD TEST DATA
# ============================================================

test_df = pd.read_csv(
    test_path
)

print(
    "\nTest images:",
    len(test_df)
)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(
    image_path,
    label
):

    image = tf.io.read_file(
        image_path
    )

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


# ============================================================
# DATASET
# ============================================================

dataset = tf.data.Dataset.from_tensor_slices(

    (
        test_df["image_path"].values,

        test_df["label"].values.astype(
            np.int32
        )
    )

)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(
    BATCH_SIZE
)

dataset = dataset.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "\nLoading model..."
)

# IMPORTANT:
# compile=False prevents Keras from trying to restore
# WeightedSparseCategoricalFocalLoss.

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(
    "✓ Model loaded."
)


# ============================================================
# MODEL INFORMATION
# ============================================================

print(
    "\nModel name:",
    model.name
)

print(
    "Model input:",
    model.input_shape
)

print(
    "Model output:",
    model.output_shape
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print(
    "\n[1] Generating predictions..."
)

probabilities = model.predict(
    dataset,
    verbose=1
)


# ============================================================
# PREDICTED LABELS
# ============================================================

predicted_labels = np.argmax(
    probabilities,
    axis=1
)

true_labels = (
    test_df["label"]
    .values.astype(np.int32)
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)


print(
    "\nCalculated Accuracy:",
    f"{accuracy * 100:.2f}%"
)


# ============================================================
# LOG LOSS
# ============================================================

try:

    test_loss = log_loss(
        true_labels,
        probabilities,
        labels=list(
            range(
                len(CLASS_NAMES)
            )
        )
    )

except Exception:

    test_loss = float("nan")


print(
    "Test Loss:",
    f"{test_loss:.6f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(

    true_labels,

    predicted_labels,

    labels=list(
        range(
            len(CLASS_NAMES)
        )
    ),

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)


print(
    "\nClassification Report:"
)

print(
    report
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(

    true_labels,

    predicted_labels,

    labels=list(
        range(
            len(CLASS_NAMES)
        )
    ),

    target_names=CLASS_NAMES,

    output_dict=True,

    zero_division=0

)


report_df = pd.DataFrame(
    report_dict
).transpose()


report_df.to_csv(

    os.path.join(
        EVAL_DIR,
        "classification_report.csv"
    ),

    index=True

)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    true_labels,

    predicted_labels,

    labels=list(
        range(
            len(CLASS_NAMES)
        )
    )

)


print(
    "\nConfusion Matrix:"
)

print(
    cm
)


# ============================================================
# SAVE CONFUSION MATRIX CSV
# ============================================================

cm_df = pd.DataFrame(

    cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)

cm_df.to_csv(

    os.path.join(
        EVAL_DIR,
        "confusion_matrix.csv"
    )

)


# ============================================================
# CONFUSION MATRIX IMAGE
# ============================================================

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
    range(len(CLASS_NAMES)),
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    range(len(CLASS_NAMES)),
    CLASS_NAMES
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

for i in range(
    len(CLASS_NAMES)
):

    for j in range(
        len(CLASS_NAMES)
    ):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.savefig(

    os.path.join(
        EVAL_DIR,
        "confusion_matrix.png"
    ),

    dpi=300

)

plt.close()


# ============================================================
# PREDICTIONS CSV
# ============================================================

prediction_df = test_df[
    [
        "image_id",
        "dx",
        "image_path"
    ]
].copy()


prediction_df.rename(

    columns={
        "dx": "true_class"
    },

    inplace=True

)


prediction_df[
    "predicted_class"
] = [

    CLASS_NAMES[index]

    for index in predicted_labels

]


prediction_df[
    "correct"
] = (

    prediction_df[
        "true_class"
    ]

    ==

    prediction_df[
        "predicted_class"
    ]

)


prediction_df[
    "confidence"
] = np.max(

    probabilities,

    axis=1

)


prediction_df[
    "confidence_percentage"
] = (

    prediction_df[
        "confidence"
    ] * 100

)


# ============================================================
# CLASS PROBABILITIES
# ============================================================

for index, class_name in enumerate(
    CLASS_NAMES
):

    prediction_df[
        f"{class_name}_probability"
    ] = probabilities[:, index]


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df.to_csv(

    os.path.join(
        EVAL_DIR,
        "test_predictions.csv"
    ),

    index=False

)


# ============================================================
# FINAL METRICS
# ============================================================

metrics_df = pd.DataFrame({

    "metric": [

        "Test Loss",

        "Test Accuracy",

        "Test Accuracy Percentage"

    ],

    "value": [

        test_loss,

        accuracy,

        accuracy * 100

    ]

})


metrics_df.to_csv(

    os.path.join(
        EVAL_DIR,
        "test_metrics.csv"
    ),

    index=False

)


# ============================================================
# COMPLETION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "EVALUATION COMPLETED"
)

print(
    "=" * 70
)


print(
    "\nEvaluation results:"
)

print(
    EVAL_DIR
)


print(
    "\nFinal Test Accuracy:",
    f"{accuracy * 100:.2f}%"
)


print(
    "\nSaved files:"
)

print(
    "✓ classification_report.csv"
)

print(
    "✓ confusion_matrix.csv"
)

print(
    "✓ confusion_matrix.png"
)

print(
    "✓ test_predictions.csv"
)

print(
    "✓ test_metrics.csv"
)


print(
    "\n" + "=" * 70
)

print(
    "DERMAVISION MODULE 04 FINISHED"
)

print(
    "=" * 70
)