
import streamlit as st
import torch

from PIL import Image, ImageOps, UnidentifiedImageError

from utils.model_loader import load_trained_model
from utils.predict import predict_image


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


# Application header
st.title("🌿 CropCare")

st.subheader("AI-Powered Tomato Leaf Disease Detection")

st.write(
    "Upload a tomato leaf image to identify potential "
    "diseases using our deep learning model."
)

st.divider()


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
