# ============================================================
# DERMAVISION
# MODULE 01: DATASET ANALYSIS
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\final project\DermaVision"
DATASET_DIR = r"D:\final project\HAM10000"

IMAGE_DIR_1 = os.path.join(
    DATASET_DIR,
    "HAM10000_images_part_1"
)

IMAGE_DIR_2 = os.path.join(
    DATASET_DIR,
    "HAM10000_images_part_2"
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "analysis"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DERMAVISION - MODULE 01")
print("HAM10000 DATASET ANALYSIS")
print("=" * 70)


# ============================================================
# CHECK DATASET
# ============================================================

print("\n[1] Checking dataset...")

if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_DIR}"
    )

print("Dataset:", DATASET_DIR)


# ============================================================
# FIND METADATA
# ============================================================

print("\n[2] Searching for metadata CSV...")

csv_candidates = []

for root, dirs, files in os.walk(DATASET_DIR):

    for file in files:

        if file.lower().endswith(".csv"):

            csv_candidates.append(
                os.path.join(root, file)
            )


if not csv_candidates:

    raise FileNotFoundError(
        "No CSV metadata file found inside HAM10000."
    )


print("CSV files found:")

for path in csv_candidates:
    print(" ", path)


# Prefer metadata.csv
metadata_path = None

for path in csv_candidates:

    if os.path.basename(path).lower() == "hmnist_8_8_l.csv":
        continue

    if "metadata" in os.path.basename(path).lower():

        metadata_path = path
        break


if metadata_path is None:

    metadata_path = csv_candidates[0]


print(
    "\nUsing metadata:",
    metadata_path
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    metadata_path
)

print("\n[3] Dataset information")

print(
    "Number of records:",
    len(df)
)

print(
    "Number of columns:",
    len(df.columns)
)

print(
    "\nColumns:"
)

for column in df.columns:

    print(
        " ",
        column
    )


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "image_id",
    "dx"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )


print(
    "\n✓ Required columns available."
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print(
    "\n[4] Disease distribution"
)

distribution = (
    df["dx"]
    .value_counts()
)

print(
    distribution
)


# ============================================================
# FULL CLASS NAMES
# ============================================================

class_names = {

    "akiec":
        "Actinic Keratoses / Bowen's Disease",

    "bcc":
        "Basal Cell Carcinoma",

    "bkl":
        "Benign Keratosis",

    "df":
        "Dermatofibroma",

    "mel":
        "Melanoma",

    "nv":
        "Melanocytic Nevus",

    "vasc":
        "Vascular Lesion"
}


distribution_df = pd.DataFrame({

    "class_code":
        distribution.index,

    "class_name":
        [
            class_names.get(
                x,
                x
            )
            for x in distribution.index
        ],

    "image_count":
        distribution.values

})


distribution_path = os.path.join(
    RESULTS_DIR,
    "class_distribution.csv"
)

distribution_df.to_csv(
    distribution_path,
    index=False
)


# ============================================================
# CLASS DISTRIBUTION PLOT
# ============================================================

print(
    "\n[5] Creating class distribution plot..."
)

plt.figure(
    figsize=(10, 6)
)

plt.bar(
    distribution.index,
    distribution.values
)

plt.xlabel(
    "Disease Class"
)

plt.ylabel(
    "Number of Images"
)

plt.title(
    "HAM10000 Disease Class Distribution"
)

plt.tight_layout()

plot_path = os.path.join(
    RESULTS_DIR,
    "class_distribution.png"
)

plt.savefig(
    plot_path,
    dpi=300
)

plt.close()


# ============================================================
# MISSING VALUES
# ============================================================

print(
    "\n[6] Checking missing values..."
)

missing = df.isnull().sum()

missing_df = (
    missing
    .reset_index()
)

missing_df.columns = [
    "column",
    "missing_count"
]

missing_path = os.path.join(
    RESULTS_DIR,
    "missing_values.csv"
)

missing_df.to_csv(
    missing_path,
    index=False
)

print(
    missing_df
)


# ============================================================
# IMAGE AVAILABILITY
# ============================================================

print(
    "\n[7] Checking image availability..."
)


def find_image(image_id):

    image_id = str(
        image_id
    )

    path1 = os.path.join(
        IMAGE_DIR_1,
        image_id + ".jpg"
    )

    path2 = os.path.join(
        IMAGE_DIR_2,
        image_id + ".jpg"
    )

    if os.path.exists(path1):
        return path1

    if os.path.exists(path2):
        return path2

    return None


df["image_path"] = (
    df["image_id"]
    .apply(find_image)
)

missing_images = int(
    df["image_path"]
    .isna()
    .sum()
)

available_images = (
    len(df) -
    missing_images
)


print(
    "Available images:",
    available_images
)

print(
    "Missing images:",
    missing_images
)


# ============================================================
# SAVE VERIFIED METADATA
# ============================================================

verified_path = os.path.join(
    RESULTS_DIR,
    "verified_metadata.csv"
)

df.to_csv(
    verified_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = pd.DataFrame({

    "metric": [

        "Total records",
        "Available images",
        "Missing images",
        "Number of classes"

    ],

    "value": [

        len(df),
        available_images,
        missing_images,
        df["dx"].nunique()

    ]

})

summary_path = os.path.join(
    RESULTS_DIR,
    "dataset_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)


print("\n" + "=" * 70)
print("DATASET ANALYSIS COMPLETED")
print("=" * 70)

print(
    "\nGenerated:"
)

print(
    distribution_path
)

print(
    plot_path
)

print(
    verified_path
)

print(
    summary_path
)