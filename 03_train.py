# ============================================================
# DERMAVISION
# MODULE 03: ACCURACY-OPTIMIZED EFFICIENTNETB0
# FINE-TUNED TRANSFER LEARNING
#
# HAM10000 - 7 CLASS SKIN LESION CLASSIFICATION
#
# STRATEGY:
#   1. Train/validation/test separation
#   2. Controlled minority oversampling - TRAIN ONLY
#   3. Moderate image augmentation - TRAIN ONLY
#   4. Class-specific Focal Loss with melanoma priority
#   5. Phase 1 classifier training
#   6. Phase 2 EfficientNetB0 fine-tuning
#   7. BatchNormalization kept frozen
#   8. Best model selected using VALIDATION ACCURACY
#   9. Final evaluation only on VALIDATION
#  10. TEST SET remains completely untouched
#
# OUTPUT MODEL:
#   efficientnetb0_balanced_best.keras
#
# TensorFlow 2.20 / Keras 3.x
# ============================================================


import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\final project\DermaVision"

SPLIT_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "splits"
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "model"
)

TRAINING_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "training"
)

TRAIN_CSV = os.path.join(
    SPLIT_DIR,
    "train.csv"
)

VALIDATION_CSV = os.path.join(
    SPLIT_DIR,
    "validation.csv"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "efficientnetb0_balanced_best.keras"
)


os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    TRAINING_DIR,
    exist_ok=True
)


# ============================================================
# 2. GENERAL PARAMETERS
# ============================================================

IMG_SIZE = (
    224,
    224
)

BATCH_SIZE = 32

NUM_CLASSES = 7

SEED = 42


# ============================================================
# 3. TRAINING PARAMETERS
# ============================================================

# Phase 1:
# EfficientNet backbone frozen.
# Only classifier learns.

PHASE1_EPOCHS = 15

PHASE1_LR = 2e-4


# Phase 2:
# Last part of EfficientNet is fine-tuned.

PHASE2_EPOCHS = 50

PHASE2_LR = 1e-5


# ============================================================
# 4. FOCAL LOSS
# ============================================================

FOCAL_GAMMA = 2.0

# Extra focal-loss importance for melanoma (MEL).
# Class order: akiec, bcc, bkl, df, mel, nv, vasc.
FOCAL_ALPHA = [
    1.00,   # akiec
    1.00,   # bcc
    1.00,   # bkl
    1.00,   # df
    1.75,   # mel - PRIORITY CLASS
    1.00,   # nv
    1.00    # vasc
]


# ============================================================
# 5. CONTROLLED OVERSAMPLING
# ============================================================
#
# Applied ONLY to training data.
#
# Original images are never removed.
# Extra copies are sampled with replacement.
#
# Important:
# We do NOT use additional class_weight because
# oversampling + focal loss already gives minority classes
# additional importance.
#
# MEL is given increased representation because it is the
# priority disease class for DermaVision.
# ============================================================

TARGET_MULTIPLIERS = {
    0: 1.25,      # akiec
    1: 1.25,      # bcc
    2: 1.00,      # bkl
    3: 1.25,      # df
    4: 2.00,      # mel - PRIORITY CLASS
    5: 1.00,      # nv
    6: 1.25       # vasc
}


# ============================================================
# 6. CLASS NAMES
# ============================================================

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
# 7. REPRODUCIBILITY
# ============================================================

os.environ[
    "PYTHONHASHSEED"
] = str(SEED)

random.seed(
    SEED
)

np.random.seed(
    SEED
)

tf.random.set_seed(
    SEED
)


# ============================================================
# 8. HEADER
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "DERMAVISION - MODULE 03"
)

print(
    "MEL-PRIORITY ACCURACY-OPTIMIZED EFFICIENTNETB0 FINE-TUNING"
)

print(
    "=" * 80
)

print(
    "\nTensorFlow:",
    tf.__version__
)

print(
    "Keras:",
    keras.__version__
)


# ============================================================
# 9. GPU CHECK
# ============================================================

gpus = tf.config.list_physical_devices(
    "GPU"
)

if gpus:

    print(
        "\nGPU detected:"
    )

    for gpu in gpus:

        print(
            " ",
            gpu
        )

else:

    print(
        "\nNo GPU detected."
    )

    print(
        "Training will use CPU."
    )


# ============================================================
# 10. CHECK FILES
# ============================================================

print(
    "\n[1] Checking training files..."
)


if not os.path.exists(
    TRAIN_CSV
):

    raise FileNotFoundError(
        f"\nTraining CSV not found:\n{TRAIN_CSV}"
    )


if not os.path.exists(
    VALIDATION_CSV
):

    raise FileNotFoundError(
        f"\nValidation CSV not found:\n{VALIDATION_CSV}"
    )


print(
    "✓ Training CSV found:"
)

print(
    TRAIN_CSV
)


print(
    "\n✓ Validation CSV found:"
)

print(
    VALIDATION_CSV
)


# ============================================================
# TEST-SET SEPARATION
# ============================================================
#
# Module 03 reads ONLY train.csv and validation.csv.
# test.csv is intentionally NOT loaded here.
# The test set remains untouched until Module 04.
#
# ============================================================

# ============================================================
# 11. LOAD CSV FILES
# ============================================================

print(
    "\n[2] Loading CSV files..."
)


train_df = pd.read_csv(
    TRAIN_CSV
)

validation_df = pd.read_csv(
    VALIDATION_CSV
)


print(
    "Training rows:",
    len(train_df)
)

print(
    "Validation rows:",
    len(validation_df)
)


# ============================================================
# 12. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [

    "image_path",

    "label"
]


for column in required_columns:

    if column not in train_df.columns:

        raise ValueError(
            f"Missing column '{column}' "
            f"in train.csv"
        )


    if column not in validation_df.columns:

        raise ValueError(
            f"Missing column '{column}' "
            f"in validation.csv"
        )


print(
    "\n✓ Required columns available."
)


# ============================================================
# 13. CLEAN LABELS
# ============================================================

print(
    "\n[3] Validating labels..."
)


train_df["label"] = pd.to_numeric(
    train_df["label"],
    errors="coerce"
)

validation_df["label"] = pd.to_numeric(
    validation_df["label"],
    errors="coerce"
)


train_df = train_df.dropna(
    subset=["label"]
).copy()

validation_df = validation_df.dropna(
    subset=["label"]
).copy()


train_df["label"] = (
    train_df["label"]
    .astype(int)
)

validation_df["label"] = (
    validation_df["label"]
    .astype(int)
)


if not train_df["label"].between(
    0,
    NUM_CLASSES - 1
).all():

    raise ValueError(
        "Invalid labels found in training data."
    )


if not validation_df["label"].between(
    0,
    NUM_CLASSES - 1
).all():

    raise ValueError(
        "Invalid labels found in validation data."
    )


print(
    "✓ Training labels valid."
)

print(
    "✓ Validation labels valid."
)


# ============================================================
# 14. CHECK IMAGE PATHS
# ============================================================

print(
    "\n[4] Checking image paths..."
)


train_df["image_path"] = (
    train_df["image_path"]
    .astype(str)
)

validation_df["image_path"] = (
    validation_df["image_path"]
    .astype(str)
)


train_exists = train_df[
    "image_path"
].apply(
    os.path.exists
)

validation_exists = validation_df[
    "image_path"
].apply(
    os.path.exists
)


missing_train = train_df[
    ~train_exists
]

missing_validation = validation_df[
    ~validation_exists
]


if len(missing_train) > 0:

    print(
        "\nMissing training images:",
        len(missing_train)
    )

    print(
        missing_train[
            "image_path"
        ].head(20)
    )

    raise FileNotFoundError(
        "Missing training image files."
    )


if len(missing_validation) > 0:

    print(
        "\nMissing validation images:",
        len(missing_validation)
    )

    print(
        missing_validation[
            "image_path"
        ].head(20)
    )

    raise FileNotFoundError(
        "Missing validation image files."
    )


print(
    "✓ All training image paths exist."
)

print(
    "✓ All validation image paths exist."
)


# ============================================================
# 15. ORIGINAL CLASS DISTRIBUTION
# ============================================================

print(
    "\n[5] ORIGINAL TRAINING DISTRIBUTION"
)

print(
    "-" * 50
)


train_distribution = (
    train_df[
        "label"
    ]
    .value_counts()
    .sort_index()
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    count = int(
        train_distribution.get(
            i,
            0
        )
    )

    print(
        f"{class_name:5s}: {count}"
    )


print(
    "\n[6] VALIDATION DISTRIBUTION"
)

print(
    "-" * 50
)


validation_distribution = (
    validation_df[
        "label"
    ]
    .value_counts()
    .sort_index()
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    count = int(
        validation_distribution.get(
            i,
            0
        )
    )

    print(
        f"{class_name:5s}: {count}"
    )


# ============================================================
# 16. CONTROLLED OVERSAMPLING
# ============================================================

print(
    "\n[7] Creating controlled balanced training data..."
)


balanced_parts = []


for class_id in range(
    NUM_CLASSES
):

    class_df = train_df[
        train_df["label"] == class_id
    ].copy()


    original_count = len(
        class_df
    )


    if original_count == 0:

        raise ValueError(
            f"No training samples found "
            f"for class {CLASS_NAMES[class_id]}"
        )


    multiplier = TARGET_MULTIPLIERS[
        class_id
    ]


    target_count = int(
        np.ceil(
            original_count
            *
            multiplier
        )
    )


    # --------------------------------------------------------
    # Keep all original images.
    # Add copies only if target > original.
    # --------------------------------------------------------

    if target_count > original_count:

        extra_count = (
            target_count
            -
            original_count
        )


        extra_df = class_df.sample(
            n=extra_count,
            replace=True,
            random_state=SEED + class_id
        )


        class_balanced_df = pd.concat(
            [
                class_df,
                extra_df
            ],
            ignore_index=True
        )

    else:

        class_balanced_df = (
            class_df.copy()
        )


    balanced_parts.append(
        class_balanced_df
    )


# ------------------------------------------------------------
# Combine classes
# ------------------------------------------------------------

balanced_train_df = pd.concat(
    balanced_parts,
    ignore_index=True
)


# ------------------------------------------------------------
# Shuffle
# ------------------------------------------------------------

balanced_train_df = (
    balanced_train_df
    .sample(
        frac=1.0,
        random_state=SEED
    )
    .reset_index(
        drop=True
    )
)


balanced_distribution = (
    balanced_train_df[
        "label"
    ]
    .value_counts()
    .sort_index()
)


print(
    "\nOriginal training size:",
    len(train_df)
)

print(
    "Balanced training size:",
    len(balanced_train_df)
)


print(
    "\nBalanced training distribution:"
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    count = int(
        balanced_distribution.get(
            i,
            0
        )
    )

    print(
        f"{class_name:5s}: {count}"
    )


# ============================================================
# 17. SAVE BALANCING INFORMATION
# ============================================================

balanced_distribution_df = pd.DataFrame(
    {

        "label": range(
            NUM_CLASSES
        ),

        "class_name": CLASS_NAMES,

        "original_count": [

            int(
                train_distribution.get(
                    i,
                    0
                )
            )

            for i in range(
                NUM_CLASSES
            )
        ],

        "balanced_count": [

            int(
                balanced_distribution.get(
                    i,
                    0
                )
            )

            for i in range(
                NUM_CLASSES
            )
        ],

        "multiplier": [

            TARGET_MULTIPLIERS[i]

            for i in range(
                NUM_CLASSES
            )
        ]
    }
)


balanced_distribution_path = os.path.join(
    TRAINING_DIR,
    "balanced_training_distribution.csv"
)


balanced_distribution_df.to_csv(
    balanced_distribution_path,
    index=False
)


print(
    "\n✓ Balancing information saved:"
)

print(
    balanced_distribution_path
)


# ============================================================
# 18. DATA AUGMENTATION
# ============================================================
#
# IMPORTANT:
# This augmentation is part of the Keras model.
#
# During model.fit():
#     augmentation = ON
#
# During validation/prediction:
#     augmentation = OFF
#
# Therefore validation and test images remain untouched.
# ============================================================

print(
    "\n[8] Creating moderate image augmentation..."
)


data_augmentation = keras.Sequential(

    [

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.08
        ),

        layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10
        ),

        layers.RandomTranslation(
            height_factor=0.04,
            width_factor=0.04
        ),

        layers.RandomContrast(
            0.10
        )

    ],

    name="moderate_augmentation"

)


print(
    "✓ Augmentation created."
)


# ============================================================
# 19. IMAGE LOADER
# ============================================================

def load_image(
    image_path,
    label
):

    image = tf.io.read_file(
        image_path
    )


    image = tf.image.decode_image(

        image,

        channels=3,

        expand_animations=False

    )


    image.set_shape(
        [None, None, 3]
    )


    image = tf.image.resize(
        image,
        IMG_SIZE
    )


    # EfficientNetB0 contains its own
    # input rescaling/preprocessing.
    #
    # Therefore keep image values in
    # the 0-255 range.

    image = tf.cast(
        image,
        tf.float32
    )


    return image, label


# ============================================================
# 20. CREATE TRAINING DATASET
# ============================================================

print(
    "\n[9] Creating training dataset..."
)


train_dataset = tf.data.Dataset.from_tensor_slices(

    (

        balanced_train_df[
            "image_path"
        ].values,

        balanced_train_df[
            "label"
        ].values.astype(
            np.int32
        )

    )

)


train_dataset = train_dataset.shuffle(

    buffer_size=len(
        balanced_train_df
    ),

    seed=SEED,

    reshuffle_each_iteration=True

)


train_dataset = train_dataset.map(

    load_image,

    num_parallel_calls=tf.data.AUTOTUNE

)


train_dataset = train_dataset.batch(
    BATCH_SIZE
)


train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# 21. CREATE VALIDATION DATASET
# ============================================================

print(
    "\n[10] Creating untouched validation dataset..."
)


validation_dataset = tf.data.Dataset.from_tensor_slices(

    (

        validation_df[
            "image_path"
        ].values,

        validation_df[
            "label"
        ].values.astype(
            np.int32
        )

    )

)


validation_dataset = validation_dataset.map(

    load_image,

    num_parallel_calls=tf.data.AUTOTUNE

)


validation_dataset = validation_dataset.batch(
    BATCH_SIZE
)


validation_dataset = validation_dataset.prefetch(
    tf.data.AUTOTUNE
)


print(
    "✓ Training dataset ready."
)

print(
    "✓ Validation dataset ready."
)

print(
    "✓ Validation data is NOT oversampled."
)

print(
    "✓ Validation data is NOT augmented."
)


# ============================================================
# 22. BUILD EFFICIENTNETB0
# ============================================================

print(
    "\n[11] Building EfficientNetB0..."
)


inputs = keras.Input(

    shape=(

        IMG_SIZE[0],

        IMG_SIZE[1],

        3

    ),

    name="image_input"

)


# ------------------------------------------------------------
# Augmentation
# ------------------------------------------------------------

x = data_augmentation(
    inputs
)


# ------------------------------------------------------------
# EfficientNetB0
# ------------------------------------------------------------

base_model = keras.applications.EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_shape=(

        IMG_SIZE[0],

        IMG_SIZE[1],

        3

    ),

    pooling="avg",

    name="efficientnetb0"

)


# ============================================================
# PHASE 1:
# FREEZE BACKBONE
# ============================================================

base_model.trainable = False


x = base_model(

    x,

    training=False

)


x = layers.Dropout(

    0.30,

    name="classifier_dropout"

)(x)


outputs = layers.Dense(

    NUM_CLASSES,

    activation="softmax",

    name="disease_predictions"

)(x)


model = keras.Model(

    inputs=inputs,

    outputs=outputs,

    name="DermaVision_EfficientNetB0_Balanced"

)


print(
    "\n✓ EfficientNetB0 model created."
)


# ============================================================
# 23. FOCAL LOSS
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="DermaVision"
)
class FocalLoss(
    tf.keras.losses.Loss
):

    def __init__(
        self,
        gamma=2.0,
        alpha=None,
        name="focal_loss",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.gamma = float(gamma)

        if alpha is None:
            alpha = [1.0] * NUM_CLASSES

        if len(alpha) != NUM_CLASSES:
            raise ValueError(
                f"Focal alpha must contain {NUM_CLASSES} values."
            )

        self.alpha = [float(value) for value in alpha]
        self.alpha_tensor = tf.constant(
            self.alpha,
            dtype=tf.float32
        )

    def call(
        self,
        y_true,
        y_pred
    ):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon
        )

        indices = tf.stack(
            [
                tf.range(tf.shape(y_true)[0]),
                y_true
            ],
            axis=1
        )

        true_probability = tf.gather_nd(
            y_pred,
            indices
        )

        alpha_factor = tf.gather(
            self.alpha_tensor,
            y_true
        )

        cross_entropy = -tf.math.log(
            true_probability
        )

        focal_factor = tf.pow(
            1.0 - true_probability,
            self.gamma
        )

        loss = (
            alpha_factor
            * focal_factor
            * cross_entropy
        )

        return loss

    def get_config(
        self
    ):

        config = super().get_config()

        config.update(
            {
                "gamma": self.gamma,
                "alpha": self.alpha
            }
        )

        return config


focal_loss = FocalLoss(
    gamma=FOCAL_GAMMA,
    alpha=FOCAL_ALPHA
)


print(
    "\n✓ Focal loss created."
)

print(
    "Focal gamma:",
    FOCAL_GAMMA
)

print(
    "Focal alpha:",
    FOCAL_ALPHA
)

print(
    "MEL focal-loss weight:",
    FOCAL_ALPHA[4]
)


# ============================================================
# 24. VALIDATION-ACCURACY CALLBACK
# ============================================================
#
# This callback:
#
# 1. Predicts validation data
# 2. Calculates validation accuracy
# 3. Calculates every class F1
# 4. Saves model when validation accuracy improves
#
# Therefore the final model is selected using validation accuracy.
# ============================================================

class ValidationAccuracyCheckpoint(
    keras.callbacks.Callback
):

    def __init__(
        self,
        validation_dataset,
        model_path,
        class_names,
        initial_best=-np.inf,
        initial_best_mel_f1=-np.inf,
        epoch_offset=0
    ):

        super().__init__()

        self.validation_dataset = validation_dataset
        self.model_path = model_path
        self.class_names = class_names
        self.best_val_accuracy = initial_best
        self.best_mel_f1 = initial_best_mel_f1
        self.best_macro_f1 = -np.inf
        self.epoch_offset = epoch_offset
        self.history = []

    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        logs = logs or {}

        y_true = []
        y_pred = []

        for images, labels in self.validation_dataset:

            predictions = self.model.predict(
                images,
                verbose=0
            )

            predicted_labels = np.argmax(
                predictions,
                axis=1
            )

            y_true.extend(labels.numpy())
            y_pred.extend(predicted_labels)

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        validation_accuracy = float(
            np.mean(y_true == y_pred)
        )

        macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        per_class_f1 = f1_score(
            y_true,
            y_pred,
            average=None,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )

        logs["val_macro_f1"] = float(macro_f1)
        logs["val_accuracy_external"] = validation_accuracy

        global_epoch = (
            self.epoch_offset
            + epoch
            + 1
        )

        record = {
            "epoch": global_epoch,
            "validation_accuracy": validation_accuracy,
            "macro_f1": float(macro_f1),
            "akiec_f1": float(per_class_f1[0]),
            "bcc_f1": float(per_class_f1[1]),
            "bkl_f1": float(per_class_f1[2]),
            "df_f1": float(per_class_f1[3]),
            "mel_f1": float(per_class_f1[4]),
            "nv_f1": float(per_class_f1[5]),
            "vasc_f1": float(per_class_f1[6])
        }

        self.history.append(record)

        print(
            "\nValidation Accuracy: "
            f"{validation_accuracy:.4f} "
            f"({validation_accuracy * 100:.2f}%)"
        )

        print(
            f"Validation Macro-F1: {macro_f1:.4f}"
        )

        print(
            f"Validation MEL F1: {per_class_f1[4]:.4f}"
        )

        print("Per-class F1:")

        for i, class_name in enumerate(self.class_names):

            print(
                f"  {class_name:5s}: "
                f"{per_class_f1[i]:.4f}"
            )

        # Overall validation accuracy is the primary metric.
        # MEL F1 is the first tie-breaker because melanoma is
        # the priority class for DermaVision. Macro-F1 is the
        # final tie-breaker.
        current_mel_f1 = float(per_class_f1[4])

        accuracy_improved = (
            validation_accuracy
            >
            self.best_val_accuracy + 1e-12
        )

        accuracy_tied = np.isclose(
            validation_accuracy,
            self.best_val_accuracy,
            atol=1e-12
        )

        mel_improved = (
            current_mel_f1
            >
            self.best_mel_f1 + 1e-12
        )

        macro_improved = (
            macro_f1
            >
            self.best_macro_f1 + 1e-12
        )

        should_save = (
            accuracy_improved
            or
            (
                accuracy_tied
                and
                (
                    mel_improved
                    or
                    (
                        np.isclose(
                            current_mel_f1,
                            self.best_mel_f1,
                            atol=1e-12
                        )
                        and macro_improved
                    )
                )
            )
        )

        if should_save:

            self.best_val_accuracy = validation_accuracy
            self.best_mel_f1 = current_mel_f1
            self.best_macro_f1 = float(macro_f1)

            self.model.save(
                self.model_path
            )

            print(
                "\n✓ NEW BEST VALIDATION-ACCURACY MODEL SAVED"
            )

            print(
                "✓ Best validation accuracy: "
                f"{self.best_val_accuracy:.4f} "
                f"({self.best_val_accuracy * 100:.2f}%)"
            )

        else:

            print(
                "\nBest validation accuracy remains: "
                f"{self.best_val_accuracy:.4f} "
                f"({self.best_val_accuracy * 100:.2f}%)"
            )


# ============================================================
# 25. PHASE 1 TRAINING
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "PHASE 1 - CLASSIFIER TRAINING"
)

print(
    "=" * 80
)


model.compile(

    optimizer=keras.optimizers.Adam(

        learning_rate=PHASE1_LR

    ),

    loss=focal_loss,

    metrics=[

        keras.metrics.SparseCategoricalAccuracy(

            name="accuracy"

        )

    ]

)


print(
    "\nPhase 1 learning rate:",
    PHASE1_LR
)


# ============================================================
# PHASE 1 CALLBACK
# ============================================================

accuracy_callback1 = ValidationAccuracyCheckpoint(

    validation_dataset=

    validation_dataset,

    model_path=

    MODEL_PATH,

    class_names=

    CLASS_NAMES,

    initial_best=

    -np.inf,

    epoch_offset=

    0

)


# ------------------------------------------------------------
# Early stopping based on Macro-F1
# ------------------------------------------------------------

early_stopping1 = keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    mode="max",

    patience=4,

    min_delta=0.001,

    restore_best_weights=False,

    verbose=1

)


# ------------------------------------------------------------
# Reduce LR based on validation loss
# ------------------------------------------------------------

reduce_lr1 = keras.callbacks.ReduceLROnPlateau(

    monitor="val_accuracy",

    mode="max",

    factor=0.5,

    patience=3,

    min_lr=1e-7,

    verbose=1

)


# ============================================================
# TRAIN PHASE 1
# ============================================================

history1 = model.fit(

    train_dataset,

    validation_data=
    validation_dataset,

    epochs=
    PHASE1_EPOCHS,

    callbacks=[

        accuracy_callback1,

        early_stopping1,

        reduce_lr1

    ],

    verbose=1

)


phase1_epochs_completed = len(
    history1.history["loss"]
)


print(
    "\n✓ Phase 1 completed."
)

print(
    "Phase 1 epochs completed:",
    phase1_epochs_completed
)

print(
    "Best Phase 1 validation accuracy:",
    f"{accuracy_callback1.best_val_accuracy:.4f}"
)


# ============================================================
# 26. PHASE 2 - FINE-TUNING
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "PHASE 2 - EFFICIENTNETB0 FINE-TUNING"
)

print(
    "=" * 80
)


# ------------------------------------------------------------
# Unfreeze EfficientNet
# ------------------------------------------------------------

base_model.trainable = True


total_layers = len(
    base_model.layers
)


print(
    "\nTotal EfficientNetB0 layers:",
    total_layers
)


# ------------------------------------------------------------
# Fine-tune approximately final 40%
# ------------------------------------------------------------

fine_tune_from = int(

    total_layers
    *
    0.60

)


print(
    "Fine-tuning from layer:",
    fine_tune_from
)


for index, layer in enumerate(

    base_model.layers

):

    if index < fine_tune_from:

        layer.trainable = False

    else:

        layer.trainable = True


# ------------------------------------------------------------
# ALWAYS freeze BatchNormalization
# ------------------------------------------------------------

for layer in base_model.layers:

    if isinstance(

        layer,

        layers.BatchNormalization

    ):

        layer.trainable = False


# ------------------------------------------------------------
# Count trainable layers
# ------------------------------------------------------------

trainable_layers = [

    layer.name

    for layer in base_model.layers

    if layer.trainable

]


print(
    "\nTrainable EfficientNet layers:",
    len(trainable_layers)
)


print(
    "BatchNormalization layers remain frozen."
)


# ============================================================
# 27. RECOMPILE FOR FINE-TUNING
# ============================================================

model.compile(

    optimizer=keras.optimizers.Adam(

        learning_rate=PHASE2_LR

    ),

    loss=focal_loss,

    metrics=[

        keras.metrics.SparseCategoricalAccuracy(

            name="accuracy"

        )

    ]

)


print(
    "\n✓ Phase 2 model compiled."
)

print(
    "Phase 2 learning rate:",
    PHASE2_LR
)


# ============================================================
# PHASE 2 CALLBACK
# ============================================================

accuracy_callback2 = ValidationAccuracyCheckpoint(

    validation_dataset=

    validation_dataset,

    model_path=

    MODEL_PATH,

    class_names=

    CLASS_NAMES,

    initial_best=

    accuracy_callback1.best_val_accuracy,

    initial_best_mel_f1=

    accuracy_callback1.best_mel_f1,

    epoch_offset=

    phase1_epochs_completed

)


early_stopping2 = keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    mode="max",

    patience=7,

    min_delta=0.001,

    restore_best_weights=False,

    verbose=1

)


reduce_lr2 = keras.callbacks.ReduceLROnPlateau(

    monitor="val_accuracy",

    mode="max",

    factor=0.5,

    patience=3,

    min_lr=1e-7,

    verbose=1

)


# ============================================================
# TRAIN PHASE 2
# ============================================================

history2 = model.fit(

    train_dataset,

    validation_data=
    validation_dataset,

    epochs=
    PHASE2_EPOCHS,

    callbacks=[

        accuracy_callback2,

        early_stopping2,

        reduce_lr2

    ],

    verbose=1

)


phase2_epochs_completed = len(
    history2.history["loss"]
)


print(
    "\n✓ Phase 2 completed."
)


print(
    "Phase 2 epochs completed:",
    phase2_epochs_completed
)


print(
    "Best overall validation accuracy:",
    f"{accuracy_callback2.best_val_accuracy:.4f}"
)


# ============================================================
# 28. COMBINE MACRO-F1 HISTORY
# ============================================================

macro_f1_history = (

    accuracy_callback1.history

    +

    accuracy_callback2.history

)


macro_f1_history_df = pd.DataFrame(

    macro_f1_history

)


macro_f1_history_path = os.path.join(

    TRAINING_DIR,

    "validation_macro_f1_history.csv"

)


macro_f1_history_df.to_csv(

    macro_f1_history_path,

    index=False

)


print(
    "\n✓ Macro-F1 history saved:"
)

print(
    macro_f1_history_path
)


# ============================================================
# 29. COMBINE TRAINING HISTORY
# ============================================================

history1_df = pd.DataFrame(
    history1.history
)

history2_df = pd.DataFrame(
    history2.history
)


history1_df[
    "phase"
] = "phase1"


history2_df[
    "phase"
] = "phase2"


history1_df[
    "epoch"
] = np.arange(

    1,

    len(history1_df) + 1

)


history2_df[
    "epoch"
] = np.arange(

    len(history1_df) + 1,

    len(history1_df)
    +
    len(history2_df)
    +
    1

)


history_df = pd.concat(

    [

        history1_df,

        history2_df

    ],

    ignore_index=True

)


history_csv = os.path.join(

    TRAINING_DIR,

    "balanced_training_history.csv"

)


history_df.to_csv(

    history_csv,

    index=False

)


print(
    "\n✓ Training history saved:"
)

print(
    history_csv
)


# ============================================================
# 30. CHECK BEST MODEL
# ============================================================

print(
    "\n[12] Checking best validation-accuracy model..."
)


if not os.path.exists(
    MODEL_PATH
):

    raise RuntimeError(

        "Best validation-accuracy model was not saved."

    )


print(
    "✓ Best model exists:"
)

print(
    MODEL_PATH
)


# ============================================================
# 31. LOAD BEST MODEL
# ============================================================

print(
    "\n[13] Loading best validation-accuracy model..."
)


best_model = keras.models.load_model(

    MODEL_PATH,

    compile=False

)


print(
    "✓ Best model loaded."
)


# ============================================================
# 32. RECOMPILE BEST MODEL
# ============================================================

best_model.compile(

    optimizer=keras.optimizers.Adam(

        learning_rate=PHASE2_LR

    ),

    loss=focal_loss,

    metrics=[

        keras.metrics.SparseCategoricalAccuracy(

            name="accuracy"

        )

    ]

)


# ============================================================
# 33. FINAL VALIDATION EVALUATION
# ============================================================

print(
    "\n[14] Final validation evaluation..."
)


final_results = best_model.evaluate(

    validation_dataset,

    verbose=1

)


final_loss = float(
    final_results[0]
)


final_accuracy = float(
    final_results[1]
)


print(
    "\nFinal validation loss:",
    f"{final_loss:.4f}"
)


print(
    "Final validation accuracy:",
    f"{final_accuracy * 100:.2f}%"
)


# ============================================================
# 34. FINAL VALIDATION PREDICTIONS
# ============================================================

print(
    "\nCalculating final validation predictions..."
)


y_true = []

y_pred = []

y_prob = []


for images, labels in validation_dataset:

    probabilities = best_model.predict(

        images,

        verbose=0

    )


    predictions = np.argmax(

        probabilities,

        axis=1

    )


    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predictions
    )

    y_prob.extend(
        probabilities
    )


y_true = np.asarray(
    y_true
)

y_pred = np.asarray(
    y_pred
)

y_prob = np.asarray(
    y_prob
)


# ============================================================
# 35. FINAL MACRO-F1
# ============================================================

final_macro_f1 = f1_score(

    y_true,

    y_pred,

    average="macro",

    zero_division=0

)


weighted_f1 = f1_score(

    y_true,

    y_pred,

    average="weighted",

    zero_division=0

)


print(
    "\nFinal validation Macro-F1:",
    f"{final_macro_f1:.4f}"
)


print(
    "Final validation Weighted-F1:",
    f"{weighted_f1:.4f}"
)


# ============================================================
# 36. PER-CLASS F1
# ============================================================

per_class_f1 = f1_score(

    y_true,

    y_pred,

    average=None,

    labels=list(
        range(NUM_CLASSES)
    ),

    zero_division=0

)


print(
    "\nPer-class F1:"
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    print(

        f"{class_name:5s}: "
        f"{per_class_f1[i]:.4f}"

    )


# ============================================================
# 37. CLASSIFICATION REPORT
# ============================================================

report = classification_report(

    y_true,

    y_pred,

    labels=list(
        range(NUM_CLASSES)
    ),

    target_names=CLASS_NAMES,

    output_dict=True,

    zero_division=0

)


report_df = pd.DataFrame(
    report
).transpose()


report_path = os.path.join(

    TRAINING_DIR,

    "balanced_final_validation_classification_report.csv"

)


report_df.to_csv(

    report_path

)


print(
    "\n✓ Classification report saved:"
)

print(
    report_path
)


# ============================================================
# 38. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_true,

    y_pred,

    labels=list(
        range(NUM_CLASSES)
    )

)


cm_df = pd.DataFrame(

    cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

)


cm_path = os.path.join(

    TRAINING_DIR,

    "balanced_final_validation_confusion_matrix.csv"

)


cm_df.to_csv(

    cm_path

)


print(
    "\n✓ Confusion matrix saved:"
)

print(
    cm_path
)


# ============================================================
# 39. MELANOMA PERFORMANCE
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "MELANOMA PERFORMANCE"
)

print(
    "=" * 80
)


mel_report = classification_report(

    y_true,

    y_pred,

    labels=[4],

    target_names=["mel"],

    output_dict=True,

    zero_division=0

)


mel_precision = float(

    mel_report[
        "mel"
    ][
        "precision"
    ]

)


mel_recall = float(

    mel_report[
        "mel"
    ][
        "recall"
    ]

)


mel_f1 = float(

    mel_report[
        "mel"
    ][
        "f1-score"
    ]

)


print(
    "\nMelanoma precision:",
    f"{mel_precision:.4f}"
)


print(
    "Melanoma recall:",
    f"{mel_recall:.4f}"
)


print(
    "Melanoma F1:",
    f"{mel_f1:.4f}"
)


# ============================================================
# 40. MELANOMA CONFUSION DETAILS
# ============================================================

mel_class_id = 4


TP_mel = int(
    cm[
        mel_class_id,
        mel_class_id
    ]
)


FN_mel = int(

    np.sum(
        cm[
            mel_class_id,
            :
        ]
    )
    -
    TP_mel

)


FP_mel = int(

    np.sum(
        cm[
            :,
            mel_class_id
        ]
    )
    -
    TP_mel

)


print(
    "\nMelanoma confusion details:"
)


print(
    "True Positives:",
    TP_mel
)


print(
    "False Negatives:",
    FN_mel
)


print(
    "False Positives:",
    FP_mel
)


# ============================================================
# 41. SAVE MELANOMA METRICS
# ============================================================

mel_metrics_df = pd.DataFrame(

    {

        "metric": [

            "mel_precision",

            "mel_recall",

            "mel_f1",

            "mel_true_positives",

            "mel_false_negatives",

            "mel_false_positives"

        ],

        "value": [

            mel_precision,

            mel_recall,

            mel_f1,

            TP_mel,

            FN_mel,

            FP_mel

        ]

    }

)


mel_metrics_path = os.path.join(

    TRAINING_DIR,

    "balanced_melanoma_validation_metrics.csv"

)


mel_metrics_df.to_csv(

    mel_metrics_path,

    index=False

)


print(
    "\n✓ Melanoma metrics saved:"
)

print(
    mel_metrics_path
)


# ============================================================
# 42. PER-CLASS RESULT TABLE
# ============================================================

per_class_rows = []


for i, class_name in enumerate(
    CLASS_NAMES
):

    class_report = report[
        class_name
    ]


    per_class_rows.append(

        {

            "label":
            i,

            "class":
            class_name,

            "precision":
            class_report[
                "precision"
            ],

            "recall":
            class_report[
                "recall"
            ],

            "f1_score":
            class_report[
                "f1-score"
            ],

            "support":
            class_report[
                "support"
            ]

        }

    )


per_class_results_df = pd.DataFrame(

    per_class_rows

)


per_class_results_path = os.path.join(

    TRAINING_DIR,

    "balanced_per_class_validation_results.csv"

)


per_class_results_df.to_csv(

    per_class_results_path,

    index=False

)


print(
    "\n✓ Per-class results saved:"
)

print(
    per_class_results_path
)


# ============================================================
# 43. FINAL TRAINING METRICS
# ============================================================

total_training_epochs = (

    phase1_epochs_completed

    +

    phase2_epochs_completed

)


final_metrics_df = pd.DataFrame(

    {

        "metric": [

            "validation_loss",

            "validation_accuracy",

            "validation_macro_f1",

            "validation_weighted_f1",

            "melanoma_precision",

            "melanoma_recall",

            "melanoma_f1",

            "original_training_images",

            "balanced_training_images",

            "validation_images",

            "batch_size",

            "phase1_epochs_completed",

            "phase2_epochs_completed",

            "total_epochs",

            "phase1_learning_rate",

            "phase2_learning_rate",

            "mel_focal_weight",

            "best_validation_accuracy"

        ],

        "value": [

            final_loss,

            final_accuracy,

            final_macro_f1,

            weighted_f1,

            mel_precision,

            mel_recall,

            mel_f1,

            len(train_df),

            len(balanced_train_df),

            len(validation_df),

            BATCH_SIZE,

            phase1_epochs_completed,

            phase2_epochs_completed,

            total_training_epochs,

            PHASE1_LR,

            PHASE2_LR,

            FOCAL_ALPHA[4],

            accuracy_callback2.best_val_accuracy

        ]

    }

)


final_metrics_path = os.path.join(

    TRAINING_DIR,

    "balanced_final_training_metrics.csv"

)


final_metrics_df.to_csv(

    final_metrics_path,

    index=False

)


print(
    "\n✓ Final training metrics saved:"
)

print(
    final_metrics_path
)


# ============================================================
# 44. ACCURACY PLOT
# ============================================================

print(
    "\n[15] Creating training plots..."
)


phase1_end = (
    phase1_epochs_completed
)


plt.figure(
    figsize=(10, 6)
)


plt.plot(

    history_df[
        "accuracy"
    ].values,

    label="Training Accuracy"

)


plt.plot(

    history_df[
        "val_accuracy"
    ].values,

    label="Validation Accuracy"

)


plt.axvline(

    phase1_end - 1,

    linestyle="--",

    label="Phase 2 Start"

)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "DermaVision Training Accuracy"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


accuracy_plot = os.path.join(

    TRAINING_DIR,

    "balanced_accuracy.png"

)


plt.savefig(

    accuracy_plot,

    dpi=300

)


plt.close()


# ============================================================
# 45. LOSS PLOT
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(

    history_df[
        "loss"
    ].values,

    label="Training Loss"

)


plt.plot(

    history_df[
        "val_loss"
    ].values,

    label="Validation Loss"

)


plt.axvline(

    phase1_end - 1,

    linestyle="--",

    label="Phase 2 Start"

)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.title(
    "DermaVision Training Loss"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


loss_plot = os.path.join(

    TRAINING_DIR,

    "balanced_loss.png"

)


plt.savefig(

    loss_plot,

    dpi=300

)


plt.close()


# ============================================================
# 46. PER-CLASS F1 PLOT
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.bar(

    CLASS_NAMES,

    per_class_f1

)


plt.xlabel(
    "Disease Class"
)

plt.ylabel(
    "F1 Score"
)

plt.title(
    "DermaVision Validation Per-Class F1"
)

plt.ylim(
    0,
    1
)

plt.grid(

    axis="y",

    alpha=0.3

)


plt.tight_layout()


f1_plot = os.path.join(

    TRAINING_DIR,

    "balanced_per_class_f1.png"

)


plt.savefig(

    f1_plot,

    dpi=300

)


plt.close()


# ============================================================
# 47. MACRO-F1 PLOT
# ============================================================

if len(
    macro_f1_history_df
) > 0:

    plt.figure(
        figsize=(10, 6)
    )


    plt.plot(

        macro_f1_history_df[
            "epoch"
        ],

        macro_f1_history_df[
            "macro_f1"
        ],

        marker="o",

        label="Validation Macro-F1"

    )


    plt.plot(

        macro_f1_history_df[
            "epoch"
        ],

        macro_f1_history_df[
            "mel_f1"
        ],

        marker="o",

        label="Validation MEL F1"

    )


    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "F1 Score"
    )

    plt.title(
        "Validation Macro-F1 and Melanoma F1"
    )

    plt.ylim(
        0,
        1
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )


    plt.tight_layout()


    macro_f1_plot = os.path.join(

        TRAINING_DIR,

        "validation_macro_f1.png"

    )


    plt.savefig(

        macro_f1_plot,

        dpi=300

    )


    plt.close()


print(
    "✓ Training plots saved."
)


# ============================================================
# 48. FINAL OUTPUT
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "ACCURACY-OPTIMIZED TRAINING COMPLETED"
)

print(
    "=" * 80
)


print(
    "\nBEST MODEL:"
)

print(
    MODEL_PATH
)


print(
    "\nTraining:"
)

print(
    "Original training images:",
    len(train_df)
)

print(
    "Balanced training images:",
    len(balanced_train_df)
)

print(
    "Validation images:",
    len(validation_df)
)


print(
    "\nTraining epochs:"
)

print(
    "Phase 1:",
    phase1_epochs_completed
)

print(
    "Phase 2:",
    phase2_epochs_completed
)

print(
    "Total:",
    total_training_epochs
)


print(
    "\nFINAL VALIDATION RESULTS:"
)

print(
    "Validation accuracy:",
    f"{final_accuracy * 100:.2f}%"
)

print(
    "Validation Macro-F1:",
    f"{final_macro_f1:.4f}"
)

print(
    "Validation Weighted-F1:",
    f"{weighted_f1:.4f}"
)


print(
    "\nMELANOMA:"
)

print(
    "Precision:",
    f"{mel_precision:.4f}"
)

print(
    "Recall:",
    f"{mel_recall:.4f}"
)

print(
    "F1:",
    f"{mel_f1:.4f}"
)


print(
    "\nTRAINING STRATEGY:"
)

print(
    "1. Controlled minority oversampling with reduced class amplification"
)

print(
    "2. Moderate lesion-preserving augmentation"
)

print(
    "3. Class-specific Focal Loss with melanoma priority"
)

print(
    "4. Phase 1 classifier training"
)

print(
    "5. Phase 2 EfficientNetB0 fine-tuning"
)

print(
    "6. BatchNormalization frozen"
)

print(
    "7. Best model selected using validation accuracy"
)


print(
    "\nDATA SEPARATION:"
)

print(
    "Training data: used for learning"
)

print(
    "Validation data: used for model selection"
)

print(
    "Test data: NOT used during training"
)


print(
    "\nGRAD-CAM TARGET LAYER:"
)

print(
    "efficientnetb0/top_conv"
)


print(
    "\nImportant:"
)

print(
    "The 100-image test set must remain untouched."
)

print(
    "Run your test_100 diagnostic script only AFTER"
)

print(
    "this new model has finished training."
)


print(
    "\n" + "=" * 80
)

print(
    "DERMAVISION MODULE 03 FINISHED"
)

print(
    "=" * 80
)