
import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt


# ================================================================
# DERMAVISION - MODULE 06
# SINGLE IMAGE PREDICTION + GRAD-CAM
# ================================================================

print("=" * 70)
print("DERMAVISION - MODULE 06")
print("SINGLE IMAGE PREDICTION + GRAD-CAM")
print("=" * 70)

print("\nTensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)


# ================================================================
# PATHS
# ================================================================

MODEL_PATH = r"D:\final project\DermaVision\model\efficientnetb0_balanced_best.keras"

OUTPUT_DIR = r"D:\final project\DermaVision\results\prediction"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# CLASS NAMES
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


# ================================================================
# CHECK COMMAND-LINE IMAGE
# ================================================================

if len(sys.argv) < 2:

    print("\nNo image path supplied.")

    print("\nUsage:")
    print(
        'python -u "D:\\final project\\DermaVision\\06_prediction.py" '
        '"D:\\path\\image.jpg"'
    )

    print("\nExample:")
    print(
        'python -u "D:\\final project\\DermaVision\\06_prediction.py" '
        '"D:\\final project\\HAM10000\\HAM10000_images_part_2\\ISIC_0029401.jpg"'
    )

    print("\nModule 06 is ready.")
    print("Please provide an image path.")

    sys.exit(0)


IMAGE_PATH = sys.argv[1]


# ================================================================
# [1] CHECK MODEL
# ================================================================

print("\n[1] Checking trained model...")

if not os.path.isfile(MODEL_PATH):

    print("\nERROR: Model not found:")
    print(MODEL_PATH)

    sys.exit(1)

print("✓ Model found:")
print(MODEL_PATH)


# ================================================================
# [2] CHECK IMAGE
# ================================================================

print("\n[2] Checking input image...")

if not os.path.isfile(IMAGE_PATH):

    print("\nERROR: Image not found:")
    print(IMAGE_PATH)

    sys.exit(1)

print("✓ Image found:")
print(IMAGE_PATH)


# ================================================================
# [3] LOAD MODEL
# ================================================================

print("\n[3] Loading trained model...")

try:

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

except Exception as e:

    print("\nERROR: Could not load model.")
    print(str(e))

    sys.exit(1)


print("✓ Model loaded successfully.")
print("Model name:", model.name)
print("Model input:", model.input_shape)
print("Model output:", model.output_shape)


# ================================================================
# [4] GET NESTED EFFICIENTNETB0
# ================================================================

print("\n[4] Locating EfficientNetB0 backbone...")

try:

    efficientnet = model.get_layer(
        "efficientnetb0"
    )

except Exception as e:

    print("\nERROR: EfficientNetB0 backbone not found.")

    print("\nTop-level model layers:")

    for i, layer in enumerate(model.layers):

        print(
            f"{i:03d} | "
            f"{layer.name:35s} | "
            f"{type(layer).__name__}"
        )

    sys.exit(1)


print("✓ EfficientNetB0 backbone found:")
print("Name:", efficientnet.name)
print("Input:", efficientnet.input_shape)
print("Output:", efficientnet.output_shape)


# ================================================================
# [5] GET TOP_CONV INSIDE EFFICIENTNET
# ================================================================

print("\n[5] Locating Grad-CAM layer inside EfficientNetB0...")

try:

    gradcam_layer = efficientnet.get_layer(
        "top_conv"
    )

except Exception as e:

    print("\nERROR: top_conv was not found inside EfficientNetB0.")
    print(str(e))

    print("\nSearching Conv2D layers inside EfficientNetB0:")

    for layer in efficientnet.layers:

        if isinstance(layer, keras.layers.Conv2D):

            print(
                f"{layer.name:35s} | "
                f"{layer.output.shape}"
            )

    sys.exit(1)


print("✓ Grad-CAM layer found:")
print("Name:", gradcam_layer.name)
print("Type:", type(gradcam_layer).__name__)
print("Output:", gradcam_layer.output.shape)


# ================================================================
# IMPORTANT
#
# Your model is nested:
#
# image_input
#      ↓
# data_augmentation
#      ↓
# efficientnetb0
#      ↓
# top_conv
#      ↓
# avg_pool
#      ↓
# disease_predictions
#
# Therefore top_conv MUST be obtained using:
#
# efficientnet.get_layer("top_conv")
#
# NOT:
#
# model.get_layer("top_conv")
#
# ================================================================


# ================================================================
# [6] BUILD GRAD-CAM MODEL
# ================================================================

print("\n[6] Building Grad-CAM model...")


try:

    # Create a model that starts from EfficientNet input
    # and returns the top_conv activation.

    efficientnet_grad_model = keras.Model(
        inputs=efficientnet.input,
        outputs=gradcam_layer.output,
        name="GradCAM_EfficientNet"
    )

except Exception as e:

    print("\nERROR while creating internal Grad-CAM model.")
    print(str(e))

    sys.exit(1)


print("✓ Internal Grad-CAM model created.")


# ================================================================
# [7] LOAD IMAGE
# ================================================================

print("\n[7] Loading image...")

try:

    original_img = image.load_img(
        IMAGE_PATH
    )

    original_array = image.img_to_array(
        original_img
    )

    original_array = original_array.astype(
        np.uint8
    )

    # EfficientNet expects 224 x 224
    img = image.load_img(
        IMAGE_PATH,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(
        img
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array.astype(
        np.float32
    )

    print("\n--- INPUT DIAGNOSTICS ---")
    print("Shape :", img_array.shape)
    print("Dtype :", img_array.dtype)
    print("Min   :", img_array.min())
    print("Max   :", img_array.max())
    print("Mean  :", img_array.mean())
    print("First pixels:", img_array[0, 0, 0, :])
    print("-------------------------")

except Exception as e:

    print("\nERROR while loading image.")
    print(str(e))

    sys.exit(1)


print("✓ Image loaded.")
print("Model input image shape:", img_array.shape)
print("Original image shape:", original_array.shape)


# ================================================================
# [8] PREDICTION
# ================================================================

print("\n[8] Generating prediction...")

try:

    predictions = model.predict(
        img_array,
        verbose=0
    )

except Exception as e:

    print("\nERROR during prediction.")
    print(str(e))

    sys.exit(1)


predictions = predictions[0]


# ================================================================
# CHECK OUTPUT
# ================================================================

if len(predictions) != len(CLASS_NAMES):

    print("\nERROR: Model output does not match 7 classes.")

    print("Model output classes:", len(predictions))
    print("Expected classes:", len(CLASS_NAMES))

    sys.exit(1)


# ================================================================
# PREDICTED CLASS
# ================================================================

predicted_index = int(
    np.argmax(predictions)
)

predicted_class = CLASS_NAMES[
    predicted_index
]

confidence = float(
    predictions[predicted_index]
) * 100


print("✓ Prediction completed.")


# ================================================================
# DISPLAY PREDICTION
# ================================================================

print("\nPredicted class:")
print(predicted_class)

print("\nConfidence:")
print(f"{confidence:.2f}%")


# ================================================================
# ALL CLASS PROBABILITIES
# ================================================================

print("\nClass probabilities:")

probabilities = {}

for i, class_name in enumerate(CLASS_NAMES):

    probability = float(
        predictions[i]
    ) * 100

    probabilities[class_name] = probability

    print(
        f"{class_name:8s}: "
        f"{probability:7.2f}%"
    )


# ================================================================
# [9] GRAD-CAM
# ================================================================

print("\n[9] Generating Grad-CAM...")


try:

    # ------------------------------------------------------------
    # IMPORTANT:
    #
    # EfficientNet preprocessing is already included in your
    # trained model.
    #
    # We therefore feed the same 0-255 image to EfficientNet.
    # ------------------------------------------------------------

    efficientnet_input = tf.cast(
        img_array,
        tf.float32
    )


    # ------------------------------------------------------------
    # First get the convolutional activation.
    # ------------------------------------------------------------

    with tf.GradientTape() as tape:

        tape.watch(
            efficientnet_input
        )

        conv_outputs = efficientnet_grad_model(
            efficientnet_input,
            training=False
        )

        # Get the final prediction from the complete model
        model_output = model(
            efficientnet_input,
            training=False
        )

        class_score = model_output[
            0,
            predicted_index
        ]


    # ------------------------------------------------------------
    # Calculate gradient of predicted class
    # with respect to top_conv output.
    #
    # Because top_conv is nested, use a second explicit
    # gradient path through the complete model.
    # ------------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs = efficientnet_grad_model(
            efficientnet_input,
            training=False
        )

        tape.watch(
            conv_outputs
        )

        # Continue from top_conv through remaining EfficientNet
        # layers to get the EfficientNet feature representation.
        #
        # For this model the layers after top_conv are:
        # top_bn
        # top_activation
        # avg_pool
        #
        x = efficientnet.get_layer(
            "top_bn"
        )(conv_outputs)

        x = efficientnet.get_layer(
            "top_activation"
        )(x)

        x = efficientnet.get_layer(
            "avg_pool"
        )(x)

        # Match classifier input
        classifier_dropout = model.get_layer(
            "classifier_dropout"
        )

        disease_predictions = model.get_layer(
            "disease_predictions"
        )

        x = classifier_dropout(
            x,
            training=False
        )

        final_predictions = disease_predictions(
            x
        )

        class_score = final_predictions[
            0,
            predicted_index
        ]


    # ------------------------------------------------------------
    # Calculate gradients
    # ------------------------------------------------------------

    grads = tape.gradient(
        class_score,
        conv_outputs
    )


    if grads is None:

        raise RuntimeError(
            "Gradient calculation returned None."
        )


    # ------------------------------------------------------------
    # Global average pooling
    # ------------------------------------------------------------

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(1, 2)
    )


    # ------------------------------------------------------------
    # First image in batch
    # ------------------------------------------------------------

    conv_output = conv_outputs[0]

    pooled_grad = pooled_grads[0]


    # ------------------------------------------------------------
    # Weighted activation map
    # ------------------------------------------------------------

    heatmap = tf.reduce_sum(
        conv_output * pooled_grad,
        axis=-1
    )


    # ------------------------------------------------------------
    # ReLU
    # ------------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0
    )


    # ------------------------------------------------------------
    # Normalize
    # ------------------------------------------------------------

    maximum = tf.reduce_max(
        heatmap
    )

    if float(maximum) > 0:

        heatmap = heatmap / maximum

    else:

        print(
            "\nWARNING: Grad-CAM heatmap has zero activation."
        )


    heatmap = heatmap.numpy()


except Exception as e:

    print("\nERROR during Grad-CAM generation:")
    print(str(e))

    sys.exit(1)


print("✓ Grad-CAM generated.")
print("Heatmap shape:", heatmap.shape)


# ================================================================
# [10] RESIZE HEATMAP
# ================================================================

print("\n[10] Creating Grad-CAM visualization...")


try:

    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (
            original_array.shape[0],
            original_array.shape[1]
        )
    ).numpy()


    heatmap_resized = np.squeeze(
        heatmap_resized
    )


    # Keep range between 0 and 1
    heatmap_resized = np.clip(
        heatmap_resized,
        0,
        1
    )


except Exception as e:

    print("\nERROR resizing Grad-CAM:")
    print(str(e))

    sys.exit(1)


# ================================================================
# [11] CREATE VISUALIZATION
# ================================================================

try:

    fig = plt.figure(
        figsize=(15, 5)
    )


    # ------------------------------------------------------------
    # ORIGINAL IMAGE
    # ------------------------------------------------------------

    ax1 = plt.subplot(
        1,
        3,
        1
    )

    ax1.imshow(
        original_array
    )

    ax1.set_title(
        "Original Image"
    )

    ax1.axis(
        "off"
    )


    # ------------------------------------------------------------
    # HEATMAP
    # ------------------------------------------------------------

    ax2 = plt.subplot(
        1,
        3,
        2
    )

    ax2.imshow(
        heatmap_resized,
        cmap="jet"
    )

    ax2.set_title(
        "Grad-CAM Heatmap"
    )

    ax2.axis(
        "off"
    )


    # ------------------------------------------------------------
    # OVERLAY
    # ------------------------------------------------------------

    ax3 = plt.subplot(
        1,
        3,
        3
    )

    ax3.imshow(
        original_array
    )

    ax3.imshow(
        heatmap_resized,
        cmap="jet",
        alpha=0.45
    )

    ax3.set_title(
        "Grad-CAM Overlay\n"
        f"{predicted_class} ({confidence:.2f}%)"
    )

    ax3.axis(
        "off"
    )


    plt.tight_layout()


    # ============================================================
    # OUTPUT FILE NAME
    # ============================================================

    image_name = os.path.splitext(
        os.path.basename(
            IMAGE_PATH
        )
    )[0]


    gradcam_output = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_prediction_gradcam.png"
    )


    plt.savefig(
        gradcam_output,
        dpi=200,
        bbox_inches="tight"
    )


    plt.close()


except Exception as e:

    print("\nERROR while saving Grad-CAM image:")
    print(str(e))

    sys.exit(1)


print("✓ Grad-CAM saved:")
print(gradcam_output)


# ================================================================
# [12] SAVE PREDICTION CSV
# ================================================================

print("\n[12] Saving prediction CSV...")


try:

    csv_data = {

        "image": [
            os.path.basename(
                IMAGE_PATH
            )
        ],

        "image_path": [
            IMAGE_PATH
        ],

        "predicted_class": [
            predicted_class
        ],

        "confidence": [
            confidence
        ]
    }


    # Add probability of every class

    for class_name in CLASS_NAMES:

        csv_data[
            f"prob_{class_name}"
        ] = [
            probabilities[class_name]
        ]


    prediction_df = pd.DataFrame(
        csv_data
    )


    csv_output = os.path.join(
        OUTPUT_DIR,
        f"{image_name}_prediction.csv"
    )


    prediction_df.to_csv(
        csv_output,
        index=False
    )


except Exception as e:

    print("\nERROR while saving prediction CSV:")
    print(str(e))

    sys.exit(1)


print("✓ Prediction CSV saved:")
print(csv_output)


# ================================================================
# FINAL RESULT
# ================================================================

print("\n")
print("=" * 70)
print("MODULE 06 COMPLETED")
print("=" * 70)

print("\nImage:")
print(IMAGE_PATH)

print("\nPredicted class:")
print(predicted_class)

print("\nConfidence:")
print(f"{confidence:.2f}%")

print("\nGrad-CAM:")
print(gradcam_output)

print("\nPrediction CSV:")
print(csv_output)

print("\n")
print("=" * 70)
print("DERMAVISION MODULE 06 FINISHED")
print("=" * 70)
