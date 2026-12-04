# ============================================================
# DERMAVISION
# MODULE 02: PREPROCESSING AND DATA SPLITTING
# ============================================================

import os
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\final project\DermaVision"

ANALYSIS_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "analysis"
)

SPLIT_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "splits"
)

os.makedirs(
    SPLIT_DIR,
    exist_ok=True
)


# ============================================================
# CLASS CONFIGURATION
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


CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(
        CLASS_NAMES
    )
}


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DERMAVISION - MODULE 02")
print("PREPROCESSING AND DATA SPLITTING")
print("=" * 70)


# ============================================================
# LOAD VERIFIED METADATA
# ============================================================

metadata_path = os.path.join(
    ANALYSIS_DIR,
    "verified_metadata.csv"
)

if not os.path.exists(metadata_path):

    raise FileNotFoundError(
        "Run 01_dataset_analysis.py first."
    )


df = pd.read_csv(
    metadata_path
)


print(
    "\nTotal records:",
    len(df)
)


# ============================================================
# REMOVE MISSING IMAGES
# ============================================================

before = len(df)

df = df[
    df["image_path"].notna()
].copy()

after = len(df)

print(
    "Removed missing images:",
    before - after
)


# ============================================================
# FILTER VALID CLASSES
# ============================================================

df = df[
    df["dx"].isin(
        CLASS_NAMES
    )
].copy()


# ============================================================
# CONVERT LABELS
# ============================================================

df["label"] = (
    df["dx"]
    .map(CLASS_TO_INDEX)
    .astype(np.int32)
)


# ============================================================
# FIRST SPLIT
# TRAIN = 80%
# TEMP = 20%
# ============================================================

print(
    "\n[1] Creating training split..."
)

train_df, temp_df = train_test_split(

    df,

    test_size=0.20,

    stratify=df["label"],

    random_state=SEED

)


# ============================================================
# SECOND SPLIT
# VALIDATION = 10%
# TEST = 10%
# ============================================================

print(
    "[2] Creating validation and test splits..."
)

val_df, test_df = train_test_split(

    temp_df,

    test_size=0.50,

    stratify=temp_df["label"],

    random_state=SEED

)


# ============================================================
# RESET INDEX
# ============================================================

train_df = train_df.reset_index(
    drop=True
)

val_df = val_df.reset_index(
    drop=True
)

test_df = test_df.reset_index(
    drop=True
)


# ============================================================
# SAVE SPLITS
# ============================================================

train_path = os.path.join(
    SPLIT_DIR,
    "train.csv"
)

val_path = os.path.join(
    SPLIT_DIR,
    "validation.csv"
)

test_path = os.path.join(
    SPLIT_DIR,
    "test.csv"
)


train_df.to_csv(
    train_path,
    index=False
)

val_df.to_csv(
    val_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)


# ============================================================
# DISPLAY DISTRIBUTIONS
# ============================================================

print(
    "\nTraining:",
    len(train_df)
)

print(
    train_df["dx"].value_counts()
    .reindex(CLASS_NAMES)
)


print(
    "\nValidation:",
    len(val_df)
)

print(
    val_df["dx"].value_counts()
    .reindex(CLASS_NAMES)
)


print(
    "\nTest:",
    len(test_df)
)

print(
    test_df["dx"].value_counts()
    .reindex(CLASS_NAMES)
)


# ============================================================
# VERIFY NO OVERLAP
# ============================================================

train_ids = set(
    train_df["image_id"]
)

val_ids = set(
    val_df["image_id"]
)

test_ids = set(
    test_df["image_id"]
)


if train_ids & val_ids:

    raise RuntimeError(
        "Train/validation overlap detected."
    )


if train_ids & test_ids:

    raise RuntimeError(
        "Train/test overlap detected."
    )


if val_ids & test_ids:

    raise RuntimeError(
        "Validation/test overlap detected."
    )


print(
    "\n✓ No image overlap between splits."
)


# ============================================================
# SAVE SPLIT SUMMARY
# ============================================================

summary_df = pd.DataFrame({

    "split": [
        "train",
        "validation",
        "test"
    ],

    "images": [
        len(train_df),
        len(val_df),
        len(test_df)
    ]

})


summary_path = os.path.join(
    SPLIT_DIR,
    "split_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED")
print("=" * 70)

print(
    "\nTrain:",
    train_path
)

print(
    "Validation:",
    val_path
)

print(
    "Test:",
    test_path
)

print(
    "\nSplit ratio approximately:"
)

print(
    "80% Training"
)

print(
    "10% Validation"
)

print(
    "10% Test"
)