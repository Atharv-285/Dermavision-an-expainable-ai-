# ================================================================
# DERMAVISION - MODULE 05
# GRAD-CAM EXPLAINABILITY
# ================================================================

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow import keras


# ================================================================
# CONFIGURATION
# ================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DATASET_DIR = os.path.join(PROJECT_DIR, "HAM10000")

MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SPLITS_DIR = os.path.join(RESULTS_DIR, "splits")
GRADCAM_DIR = os.path.join(RESULTS_DIR, "gradcam")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "efficientnetb0_balanced_best.keras"
)

TEST_CSV = os.path.join(
    SPLITS_DIR,
    "test.csv"
)

OUTPUT_CSV = os.path.join(
    GRADCAM_DIR,
    "gradcam_results.csv"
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
    "akiec": "Actinic keratoses / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}


# ================================================================
# IMAGE SETTINGS
# ================================================================

IMAGE_SIZE = (224, 224)

# None = process all test images
#
# For a quick test you can temporarily use:
# MAX_IMAGES = 10
#
MAX_IMAGES = None

GRADCAM_ALPHA = 0.40


# ================================================================
# HEADER
# ================================================================

print("=" * 70)
print("DERMAVISION - MODULE 05")
print("GRAD-CAM EXPLAINABILITY")
print("=" * 70)

print()
print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)


# ================================================================
# DIRECTORIES
# ================================================================

os.makedirs(
    GRADCAM_DIR,
    exist_ok=True
)


# ================================================================
# FIND MODEL
# ================================================================

print()
print("[1] Searching for trained model...")

if not os.path.exists(MODEL_PATH):

    print("Preferred model not found:")
    print(MODEL_PATH)

    if not os.path.exists(MODEL_DIR):

        print()
        print("✗ Model directory does not exist.")
        sys.exit(1)

    model_files = [
        f
        for f in os.listdir(MODEL_DIR)
        if f.lower().endswith(
            (".keras", ".h5")
        )
    ]

    if len(model_files) == 0:

        print()
        print("✗ No .keras or .h5 model found.")
        sys.exit(1)

    preferred = [
        f
        for f in model_files
        if "efficientnet" in f.lower()
        and "best" in f.lower()
    ]

    if len(preferred) > 0:

        MODEL_PATH = os.path.join(
            MODEL_DIR,
            preferred[0]
        )

    else:

        MODEL_PATH = os.path.join(
            MODEL_DIR,
            model_files[0]
        )


print("✓ Model found:")
print(MODEL_PATH)


# ================================================================
# LOAD MODEL
# ================================================================

print()
print("[2] Loading trained model...")

try:

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

except Exception as e:

    print()
    print("✗ Model loading failed.")
    print("Error:", str(e))
    sys.exit(1)


print("✓ Model loaded successfully.")

print()
print("Model name:", model.name)
print("Model input:", model.input_shape)
print("Model output:", model.output_shape)


# ================================================================
# PRINT TOP LEVEL ARCHITECTURE
# ================================================================

print()
print("[3] Model architecture:")

for i, layer in enumerate(model.layers):

    print(
        f"  {i:02d} | "
        f"{layer.name:<40} | "
        f"{layer.__class__.__name__}"
    )


# ================================================================
# FIND EFFICIENTNET BACKBONE
# ================================================================

print()
print("[4] Finding EfficientNetB0 backbone...")

backbone = None
backbone_index = None


# ---------------------------------------------------------------
# First: search direct nested models
# ---------------------------------------------------------------

for i, layer in enumerate(model.layers):

    if isinstance(layer, keras.Model):

        name = layer.name.lower()

        if (
            "efficientnet" in name
            or "efficientnetb0" in name
        ):

            backbone = layer
            backbone_index = i
            break


# ---------------------------------------------------------------
# Second: search any nested model
# ---------------------------------------------------------------

if backbone is None:

    for i, layer in enumerate(model.layers):

        if isinstance(layer, keras.Model):

            backbone = layer
            backbone_index = i
            break


if backbone is None:

    print()
    print("✗ EfficientNet backbone could not be found.")
    print()
    print("Available top-level layers:")

    for i, layer in enumerate(model.layers):

        print(
            i,
            layer.name,
            type(layer).__name__
        )

    sys.exit(1)


print("✓ Backbone found:")
print("Name:", backbone.name)
print("Index:", backbone_index)
print("Input:", backbone.input_shape)
print("Output:", backbone.output_shape)


# ================================================================
# FIND TOP_CONV
# ================================================================

print()
print("[5] Finding Grad-CAM convolutional layer...")


def find_top_conv(network):

    """
    Recursively find EfficientNet top_conv.
    """

    # Direct search
    for layer in network.layers:

        if layer.name == "top_conv":

            return layer


    # Recursive search
    for layer in network.layers:

        if isinstance(layer, keras.Model):

            result = find_top_conv(layer)

            if result is not None:

                return result


    return None


conv_layer = find_top_conv(
    backbone
)


# ================================================================
# FALLBACK: LAST CONVOLUTIONAL LAYER
# ================================================================

if conv_layer is None:

    print("top_conv not found.")
    print("Searching for last convolutional layer...")

    conv_candidates = []


    def collect_conv_layers(network):

        found = []

        for layer in network.layers:

            if isinstance(
                layer,
                keras.layers.Conv2D
            ):

                found.append(layer)

            elif isinstance(
                layer,
                keras.Model
            ):

                found.extend(
                    collect_conv_layers(layer)
                )

        return found


    conv_candidates = collect_conv_layers(
        backbone
    )


    if len(conv_candidates) == 0:

        print()
        print("✗ No convolutional layer found.")
        sys.exit(1)


    conv_layer = conv_candidates[-1]


print()
print("✓ Grad-CAM layer selected:")
print("Layer:", conv_layer.name)
print("Type:", conv_layer.__class__.__name__)


# ================================================================
# BUILD BACKBONE GRAD-CAM MODEL
# ================================================================

print()
print("[6] Building Grad-CAM backbone...")


try:

    gradcam_backbone = keras.Model(
        inputs=backbone.input,
        outputs=[
            conv_layer.output,
            backbone.output
        ],
        name="DermaVision_GradCAM_Backbone"
    )

except Exception as e:

    print()
    print("✗ Could not build Grad-CAM backbone.")
    print("Error:", str(e))
    sys.exit(1)


print("✓ Grad-CAM backbone created.")


# ================================================================
# BUILD CLASSIFIER HEAD
# ================================================================

print()
print("[7] Building classifier head...")


# The trained model normally has:
#
# Input
#   ↓
# EfficientNetB0
#   ↓
# GlobalAveragePooling
#   ↓
# Dropout
#   ↓
# Dense(7)
#
# We rebuild the layers AFTER EfficientNet.
#
# This is important because Keras 3 can have problems when
# trying to directly connect an internal nested layer to
# model.output.
# ================================================================


head_layers = []


if backbone_index is not None:

    for layer in model.layers[
        backbone_index + 1:
    ]:

        # Skip InputLayer if present
        if isinstance(
            layer,
            keras.layers.InputLayer
        ):
            continue

        head_layers.append(
            layer
        )


print()
print("Classifier head layers:")

for i, layer in enumerate(head_layers):

    print(
        f"  {i:02d} | "
        f"{layer.name:<35} | "
        f"{layer.__class__.__name__}"
    )


# ================================================================
# VERIFY HEAD
# ================================================================

if len(head_layers) == 0:

    print()
    print("⚠ No layers found after EfficientNet.")
    print("Attempting to use the complete model directly.")


# ================================================================
# CREATE COMPLETE GRAD-CAM MODEL
# ================================================================

print()
print("[8] Creating connected Grad-CAM model...")


try:

    gradcam_input = keras.Input(
        shape=model.input_shape[1:],
        name="gradcam_input"
    )


    # ------------------------------------------------------------
    # Get convolutional activation + backbone output
    # ------------------------------------------------------------

    conv_output, backbone_output = (
        gradcam_backbone(
            gradcam_input,
            training=False
        )
    )


    # ------------------------------------------------------------
    # Pass backbone output through original classifier head
    # ------------------------------------------------------------

    head_output = backbone_output


    for layer in head_layers:

        head_output = layer(
            head_output,
            training=False
        )


    gradcam_model = keras.Model(
        inputs=gradcam_input,
        outputs=[
            conv_output,
            head_output
        ],
        name="DermaVision_GradCAM_Model"
    )


    print(
        "✓ Connected Grad-CAM model created."
    )

    print(
        "Grad-CAM output shapes:"
    )

    print(
        "  Conv output:",
        gradcam_model.output_shape[0]
    )

    print(
        "  Prediction output:",
        gradcam_model.output_shape[1]
    )


except Exception as e:

    print()
    print(
        "✗ Could not build connected Grad-CAM model."
    )

    print(
        "Error:",
        str(e)
    )

    print()
    print(
        "This usually means the saved model architecture "
        "has an unsupported custom structure."
    )

    sys.exit(1)


# ================================================================
# TEST CSV
# ================================================================

print()
print("[9] Loading test split...")


if not os.path.exists(TEST_CSV):

    print()
    print("✗ Test CSV not found:")
    print(TEST_CSV)

    print()
    print(
        "Expected:"
    )

    print(
        os.path.join(
            RESULTS_DIR,
            "splits",
            "test.csv"
        )
    )

    sys.exit(1)


test_df = pd.read_csv(
    TEST_CSV
)


print(
    "✓ Test CSV loaded."
)

print(
    "Test records:",
    len(test_df)
)

print(
    "Columns:",
    list(test_df.columns)
)


# ================================================================
# RESOLVE IMAGE PATH
# ================================================================

def resolve_image_path(row):

    candidates = []


    # ------------------------------------------------------------
    # image_path
    # ------------------------------------------------------------

    if "image_path" in row:

        value = row["image_path"]

        if pd.notna(value):

            value = str(value).strip()

            if value:

                candidates.append(value)

                candidates.append(
                    os.path.join(
                        PROJECT_DIR,
                        value
                    )
                )

                candidates.append(
                    os.path.join(
                        BASE_DIR,
                        value
                    )
                )

                candidates.append(
                    os.path.join(
                        DATASET_DIR,
                        value
                    )
                )


    # ------------------------------------------------------------
    # image_id
    # ------------------------------------------------------------

    image_id = None

    if "image_id" in row:

        if pd.notna(row["image_id"]):

            image_id = str(
                row["image_id"]
            ).strip()


    if image_id:

        # Remove extension if already present
        base_id = os.path.splitext(
            image_id
        )[0]


        filenames = [
            base_id + ".jpg",
            base_id + ".jpeg",
            base_id + ".png",
            image_id
        ]


        search_dirs = [

            DATASET_DIR,

            os.path.join(
                DATASET_DIR,
                "HAM10000_images_part_1"
            ),

            os.path.join(
                DATASET_DIR,
                "HAM10000_images_part_2"
            ),

            os.path.join(
                DATASET_DIR,
                "images"
            ),

            os.path.join(
                DATASET_DIR,
                "images",
                "HAM10000_images_part_1"
            ),

            os.path.join(
                DATASET_DIR,
                "images",
                "HAM10000_images_part_2"
            )
        ]


        for directory in search_dirs:

            for filename in filenames:

                candidates.append(
                    os.path.join(
                        directory,
                        filename
                    )
                )


    # ------------------------------------------------------------
    # Check candidates
    # ------------------------------------------------------------

    for candidate in candidates:

        try:

            if os.path.isfile(candidate):

                return os.path.abspath(
                    candidate
                )

        except Exception:

            pass


    # ------------------------------------------------------------
    # Recursive search
    # ------------------------------------------------------------

    if image_id and os.path.isdir(
        DATASET_DIR
    ):

        base_id = os.path.splitext(
            image_id
        )[0].lower()


        target_names = {
            base_id,
            base_id + ".jpg",
            base_id + ".jpeg",
            base_id + ".png"
        }


        for root, dirs, files in os.walk(
            DATASET_DIR
        ):

            for filename in files:

                if filename.lower() in target_names:

                    return os.path.abspath(
                        os.path.join(
                            root,
                            filename
                        )
                    )


    return None


# ================================================================
# IMAGE LOADING
# ================================================================

def load_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")


    original_image = image.copy()


    resized = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )


    image_array = np.asarray(
        resized,
        dtype=np.float32
    )


    batch = np.expand_dims(
        image_array,
        axis=0
    )


    return (
        original_image,
        batch
    )


# ================================================================
# PREDICTION
# ================================================================

def get_prediction(image_batch):

    prediction = model(
        tf.convert_to_tensor(
            image_batch,
            dtype=tf.float32
        ),
        training=False
    )


    prediction = np.asarray(
        prediction
    )


    if prediction.ndim != 2:

        raise RuntimeError(
            "Unexpected model output shape: "
            + str(prediction.shape)
        )


    probabilities = prediction[0]


    # ------------------------------------------------------------
    # Handle logits if necessary
    # ------------------------------------------------------------

    probability_sum = np.sum(
        probabilities
    )


    if (
        np.min(probabilities) < 0
        or
        np.max(probabilities) > 1
        or
        abs(
            probability_sum - 1.0
        ) > 0.05
    ):

        probabilities = (
            tf.nn.softmax(
                probabilities
            )
            .numpy()
        )


    predicted_label = int(
        np.argmax(
            probabilities
        )
    )


    confidence = float(
        probabilities[
            predicted_label
        ]
    )


    return (
        probabilities,
        predicted_label,
        confidence
    )


# ================================================================
# GRAD-CAM
# ================================================================

def compute_gradcam(
    image_batch,
    predicted_class
):

    """
    Compute Grad-CAM for the predicted class.

    Uses the connected Grad-CAM model:
        Input
          ↓
        EfficientNet
          ↓
        top_conv
          ↓
        classifier head
          ↓
        prediction

    Therefore gradients are calculated correctly from the
    target class score back to the convolutional feature maps.
    """


    image_tensor = tf.convert_to_tensor(
        image_batch,
        dtype=tf.float32
    )


    with tf.GradientTape() as tape:

        conv_outputs, predictions = (
            gradcam_model(
                image_tensor,
                training=False
            )
        )


        # Target class score
        target_score = predictions[
            :, predicted_class
        ]


    # ------------------------------------------------------------
    # Gradient of target class with respect to conv feature maps
    # ------------------------------------------------------------

    gradients = tape.gradient(
        target_score,
        conv_outputs
    )


    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gradients are None. "
            "The convolutional layer is not connected "
            "to the classifier output."
        )


    # ------------------------------------------------------------
    # Convert tensors
    # ------------------------------------------------------------

    conv_outputs = (
        conv_outputs.numpy()
    )

    gradients = (
        gradients.numpy()
    )


    # ------------------------------------------------------------
    # Global average pooling of gradients
    # ------------------------------------------------------------

    pooled_gradients = np.mean(
        gradients,
        axis=(1, 2)
    )


    conv_features = (
        conv_outputs[0]
    )

    pooled_gradients = (
        pooled_gradients[0]
    )


    # ------------------------------------------------------------
    # Weighted feature maps
    # ------------------------------------------------------------

    heatmap = np.sum(
        conv_features
        *
        pooled_gradients[
            np.newaxis,
            np.newaxis,
            :
        ],
        axis=-1
    )


    # ------------------------------------------------------------
    # ReLU
    # ------------------------------------------------------------

    heatmap = np.maximum(
        heatmap,
        0
    )


    # ------------------------------------------------------------
    # Normalize
    # ------------------------------------------------------------

    max_value = np.max(
        heatmap
    )


    if max_value > 0:

        heatmap = (
            heatmap
            /
            max_value
        )

    else:

        heatmap = np.zeros_like(
            heatmap
        )


    return heatmap


# ================================================================
# CREATE GRAD-CAM OVERLAY
# ================================================================

def create_gradcam_overlay(
    original_image,
    heatmap,
    alpha=GRADCAM_ALPHA
):

    # ------------------------------------------------------------
    # Resize heatmap
    # ------------------------------------------------------------

    heatmap_image = Image.fromarray(
        np.uint8(
            heatmap * 255
        )
    )


    heatmap_image = heatmap_image.resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )


    heatmap_array = np.asarray(
        heatmap_image
    )


    # ------------------------------------------------------------
    # Apply jet colormap
    # ------------------------------------------------------------

    cmap = plt.get_cmap(
        "jet"
    )


    colored_heatmap = cmap(
        heatmap_array / 255.0
    )[:, :, :3]


    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )


    # ------------------------------------------------------------
    # Original image
    # ------------------------------------------------------------

    original_array = np.asarray(
        original_image
    ).astype(
        np.float32
    )


    heatmap_rgb = (
        colored_heatmap
        .astype(
            np.float32
        )
    )


    # ------------------------------------------------------------
    # Overlay
    # ------------------------------------------------------------

    overlay = (
        alpha * heatmap_rgb
        +
        (1 - alpha)
        * original_array
    )


    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(
        np.uint8
    )


    return Image.fromarray(
        overlay
    )


# ================================================================
# SAVE VISUALIZATION
# ================================================================

def save_visualization(
    original_image,
    overlay,
    image_id,
    true_class,
    predicted_class,
    confidence
):

    filename = (
        f"{image_id}"
        f"_true_{true_class}"
        f"_pred_{predicted_class}"
        ".jpg"
    )


    output_path = os.path.join(
        GRADCAM_DIR,
        filename
    )


    # ------------------------------------------------------------
    # Create figure
    # ------------------------------------------------------------

    fig = plt.figure(
        figsize=(10, 4)
    )


    # ------------------------------------------------------------
    # Original
    # ------------------------------------------------------------

    ax1 = fig.add_subplot(
        1,
        2,
        1
    )


    ax1.imshow(
        original_image
    )


    ax1.set_title(
        f"Original\n"
        f"True: {true_class}"
    )


    ax1.axis(
        "off"
    )


    # ------------------------------------------------------------
    # Grad-CAM
    # ------------------------------------------------------------

    ax2 = fig.add_subplot(
        1,
        2,
        2
    )


    ax2.imshow(
        overlay
    )


    ax2.set_title(
        f"Grad-CAM\n"
        f"Pred: {predicted_class} "
        f"({confidence * 100:.2f}%)"
    )


    ax2.axis(
        "off"
    )


    plt.tight_layout()


    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )


    plt.close(
        fig
    )


    return output_path


# ================================================================
# SELECT TEST IMAGES
# ================================================================

print()
print("[10] Preparing test images...")


if MAX_IMAGES is not None:

    process_df = (
        test_df
        .head(MAX_IMAGES)
        .copy()
    )

else:

    process_df = (
        test_df.copy()
    )


print(
    "Images selected:",
    len(process_df)
)


# ================================================================
# RESULT STORAGE
# ================================================================

results = []

processed_count = 0
failed_count = 0
missing_count = 0


# ================================================================
# MAIN PROCESSING LOOP
# ================================================================

print()
print("[11] Generating Grad-CAM images...")
print()


for index, row in process_df.iterrows():

    image_id = (
        str(row["image_id"])
        if "image_id" in row
        else f"image_{index}"
    )


    try:

        # --------------------------------------------------------
        # TRUE CLASS
        # --------------------------------------------------------

        true_class = "unknown"


        if "dx" in row:

            if pd.notna(
                row["dx"]
            ):

                true_class = str(
                    row["dx"]
                ).strip()


        # --------------------------------------------------------
        # TRUE LABEL
        # --------------------------------------------------------

        true_label = None


        if "label" in row:

            try:

                true_label = int(
                    row["label"]
                )

            except Exception:

                true_label = None


        if (
            true_label is None
            and
            true_class in CLASS_NAMES
        ):

            true_label = (
                CLASS_NAMES.index(
                    true_class
                )
            )


        # --------------------------------------------------------
        # IMAGE PATH
        # --------------------------------------------------------

        image_path = (
            resolve_image_path(
                row
            )
        )


        if image_path is None:

            print(
                f"WARNING: Image not found: "
                f"{image_id}"
            )

            missing_count += 1

            continue


        # --------------------------------------------------------
        # LOAD IMAGE
        # --------------------------------------------------------

        (
            original_image,
            image_batch
        ) = load_image(
            image_path
        )


        # --------------------------------------------------------
        # PREDICTION
        # --------------------------------------------------------

        (
            probabilities,
            predicted_label,
            confidence
        ) = get_prediction(
            image_batch
        )


        predicted_class = (
            CLASS_NAMES[
                predicted_label
            ]
        )


        # --------------------------------------------------------
        # GRAD-CAM
        # --------------------------------------------------------

        heatmap = compute_gradcam(
            image_batch,
            predicted_label
        )


        # --------------------------------------------------------
        # OVERLAY
        # --------------------------------------------------------

        overlay = (
            create_gradcam_overlay(
                original_image,
                heatmap
            )
        )


        # --------------------------------------------------------
        # SAVE
        # --------------------------------------------------------

        output_path = (
            save_visualization(
                original_image,
                overlay,
                image_id,
                true_class,
                predicted_class,
                confidence
            )
        )


        # --------------------------------------------------------
        # CORRECT / INCORRECT
        # --------------------------------------------------------

        correct = (
            true_class
            ==
            predicted_class
        )


        # --------------------------------------------------------
        # SAVE RESULT
        # --------------------------------------------------------

        results.append(
            {
                "image_id": image_id,
                "true_class": true_class,
                "true_label": true_label,
                "predicted_class": predicted_class,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "correct": correct,
                "image_path": image_path,
                "gradcam_path": output_path
            }
        )


        processed_count += 1


        # --------------------------------------------------------
        # Progress
        # --------------------------------------------------------

        if (
            processed_count == 1
            or
            processed_count % 25 == 0
        ):

            print(
                f"Processed: "
                f"{processed_count}/"
                f"{len(process_df)}"
            )


    except Exception as e:

        failed_count += 1


        print()
        print(
            f"WARNING: Could not process "
            f"{image_id}"
        )

        print(
            "Error:",
            str(e)
        )


# ================================================================
# SAVE RESULTS CSV
# ================================================================

print()
print("[12] Saving Grad-CAM results...")


if len(results) > 0:

    results_df = pd.DataFrame(
        results
    )


    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )


    print(
        "✓ Grad-CAM results saved:"
    )

    print(
        OUTPUT_CSV
    )


else:

    results_df = pd.DataFrame()


    print(
        "✗ No Grad-CAM results generated."
    )


# ================================================================
# SUMMARY
# ================================================================

print()
print("=" * 70)
print("GRAD-CAM COMPLETED")
print("=" * 70)

print()
print(
    "Test records:",
    len(test_df)
)

print(
    "Images selected:",
    len(process_df)
)

print(
    "Images processed:",
    processed_count
)

print(
    "Images missing:",
    missing_count
)

print(
    "Images failed:",
    failed_count
)


# ================================================================
# PROCESSED IMAGE ACCURACY
# ================================================================

if len(results_df) > 0:

    gradcam_accuracy = (
        results_df["correct"]
        .mean()
    )


    print()
    print(
        f"Processed-image accuracy: "
        f"{gradcam_accuracy * 100:.2f}%"
    )


    # ------------------------------------------------------------
    # Prediction distribution
    # ------------------------------------------------------------

    print()
    print(
        "Prediction distribution:"
    )


    print(
        results_df[
            "predicted_class"
        ]
        .value_counts()
        .sort_index()
    )


    # ------------------------------------------------------------
    # True distribution
    # ------------------------------------------------------------

    print()
    print(
        "True class distribution:"
    )


    print(
        results_df[
            "true_class"
        ]
        .value_counts()
        .sort_index()
    )


# ================================================================
# OUTPUT LOCATIONS
# ================================================================

print()
print(
    "Grad-CAM images:"
)

print(
    GRADCAM_DIR
)


print()
print(
    "Grad-CAM CSV:"
)

print(
    OUTPUT_CSV
)


print()
print("=" * 70)
print("MODULE 05 FINISHED")
print("=" * 70)    