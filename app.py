
import streamlit as st
import torch
from utils.disease_info import get_disease_info

from PIL import Image, ImageOps, UnidentifiedImageError

from utils.model_loader import load_trained_model
from utils.predict import predict_image
from utils.gradcam import (
    generate_gradcam,
    create_heatmap,
    create_overlay
)


# Page configuration
st.set_page_config(
    page_title="CropCare - Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load and cache the trained model
@st.cache_resource
def get_model():

    return load_trained_model(DEVICE)


def display_gradcam(image, model, checkpoint, result):

    st.divider()

    st.header("Explainable AI — Grad-CAM")

    st.write(
        "Visualize the image regions that positively "
        "influenced the model's prediction."
    )

    show_gradcam = st.checkbox(
        "Show Grad-CAM visualization",
        value=True
    )

    if not show_gradcam:

        return

    alpha = st.slider(
        "Heatmap intensity",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.1
    )

    target_class = checkpoint["class_to_idx"][
        result["predicted_class"]
    ]

    try:

        with st.spinner("Generating Grad-CAM heatmap..."):

            cam = generate_gradcam(
                model,
                image,
                DEVICE,
                target_class
            )

            heatmap = create_heatmap(cam)

            overlay = create_overlay(
                image,
                heatmap,
                alpha
            )

    except Exception as error:

        st.warning(
            "Unable to generate Grad-CAM visualization."
        )

        st.code(str(error))

        return

    original_col, heatmap_col, overlay_col = st.columns(3)

    with original_col:

        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

    with heatmap_col:

        st.image(
            heatmap,
            caption="Grad-CAM Heatmap",
            use_container_width=True
        )

    with overlay_col:

        st.image(
            overlay,
            caption="Grad-CAM Overlay",
            use_container_width=True
        )

    if cam.max() == 0:

        st.warning(
            "No positive activation regions were identified "
            "for this prediction."
        )

    st.info(
        "Warmer colors represent regions with stronger "
        "positive influence on the predicted class. "
        "Grad-CAM does not identify exact disease boundaries "
        "or guarantee that the prediction is correct."
    )

# Application header
st.title("🌿 CropCare")

st.subheader("AI-Powered Tomato Leaf Disease Detection")

st.write(
    "Upload a tomato leaf image to identify potential "
    "diseases using our deep learning model."
)

st.divider()

def display_disease_information(class_name):

    try:

        disease = get_disease_info(class_name)

    except (OSError, ValueError):

        st.warning("Disease information is currently unavailable.")

        return

    if disease is None:

        st.warning("No information available for this class.")

        return

    st.divider()

    st.header("Disease Information and Guidance")

    st.subheader(disease["name"])

    st.write(disease["description"])

    type_col, pathogen_col = st.columns(2)

    with type_col:

        st.markdown("**Disease Type**")

        st.write(disease["type"])

    # with pathogen_col:

    #     st.markdown("**Causative Pathogen**")

    #     st.write(disease["pathogen"])

    # st.divider()

    symptoms_tab, causes_tab, prevention_tab, management_tab = st.tabs([
        "Symptoms",
        "Causes",
        "Prevention",
        "Management"
    ])

    with symptoms_tab:

        for symptom in disease["symptoms"]:

            st.markdown(f"- {symptom}")

    with causes_tab:

        for cause in disease["causes"]:

            st.markdown(f"- {cause}")

    with prevention_tab:

        for measure in disease["prevention"]:

            st.markdown(f"- {measure}")

    with management_tab:

        for recommendation in disease["management"]:

            st.markdown(f"- {recommendation}")

    if class_name == "Tomato___Late_blight":

        st.warning(
            "Suspected late blight requires prompt expert "
            "assessment because it can spread rapidly."
        )


# Load model
try:

    model, checkpoint = get_model()

except Exception as error:

    st.error("Unable to load the trained model.")

    st.code(str(error))

    st.stop()


# Sidebar
with st.sidebar:

    st.header("About CropCare")

    st.write(
        "CropCare uses deep learning to classify "
        "tomato leaf diseases from images."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** MobileNetV2")

    st.write("**Framework:** PyTorch")

    st.write("**Training dataset:** PlantVillage")

    st.write("**Input size:** 224 × 224")

    st.write(
        f"**Device:** {str(DEVICE).upper()}"
    )

    st.write(
        f"**Supported classes:** "
        f"{len(checkpoint['class_to_idx'])}"
    )

    st.divider()

    st.subheader("Supported Classes")

    st.markdown("""
    - Bacterial Spot
    - Early Blight
    - Late Blight
    - Leaf Mold
    - Septoria Leaf Spot
    - Healthy
    """)

    st.divider()

    st.caption(
        "Developed as an AI Engineering project."
    )


# Image uploader
uploaded_file = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # Validate and open image
    try:

        with Image.open(uploaded_file) as source:

            image = ImageOps.exif_transpose(source)

            image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):

        st.error(
            "Invalid image. Please upload a valid image file."
        )

        st.stop()

    # Generate prediction
    with st.spinner("Analyzing leaf image..."):

        result = predict_image(
            model,
            image,
            checkpoint["class_to_idx"],
            DEVICE
        )

    # Display uploaded image and prediction
    image_column, result_column = st.columns(2)

    with image_column:

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption=uploaded_file.name,
            use_container_width=True
        )

    with result_column:

        st.subheader("Prediction Result")

        disease_name = result["disease_name"]

        confidence = result["confidence"]

        if disease_name == "Healthy":

            st.success("Prediction: Healthy")

        else:

            st.warning(
                f"Predicted Disease: {disease_name}"
            )

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        st.caption(
            "Confidence represents the model's Softmax "
            "score, not a guarantee of diagnosis."
        )

    st.divider()

    # Display probabilities for all classes
    st.subheader("Class Probabilities")

    for name, probability in result["class_probabilities"].items():

        label_column, bar_column, value_column = st.columns(
            [2, 5, 1]
        )

        with label_column:

            st.write(name)

        with bar_column:

            st.progress(probability)

        with value_column:

            st.write(f"{probability * 100:.2f}%")

    display_gradcam(
        image,
        model,
        checkpoint,
        result
    )

    display_disease_information(
        result["predicted_class"]
    )

else:

    st.info(
        "Upload a tomato leaf image to begin disease detection."
    )


# Application footer
st.divider()

st.caption(
    "CropCare is an educational AI prototype trained on "
    "PlantVillage images. It supports only six tomato leaf "
    "classes and may produce incorrect predictions on "
    "real-world images or unsupported plants. "
    "It is not a substitute for professional agricultural advice."
)
