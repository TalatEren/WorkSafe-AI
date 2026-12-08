
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import pandas as pd
import io

st.set_page_config(
    page_title="WorkSafe AI",
    page_icon="🦺",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO(str(Path(__file__).parent / "best.pt"))

model = load_model()

st.title("🦺 WorkSafe AI")
st.subheader("Intelligent Construction Safety Detection")

st.write("Upload an image to detect safety equipment and potential workplace safety violations.")

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold", 0.10, 0.95, 0.25, 0.05
)

st.sidebar.success("Custom-trained YOLO11n")

st.sidebar.header("Model Performance")
st.sidebar.write("Precision: 82.51%")
st.sidebar.write("Recall: 65.69%")
st.sidebar.write("F1-score: 73.14%")
st.sidebar.write("mAP50: 73.07%")
st.sidebar.write("Object Classes: 12")

uploaded = st.file_uploader(
    "Upload a construction site image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with st.spinner("Analyzing image..."):
        result = model.predict(
            image,
            conf=confidence,
            imgsz=640,
            device="cpu",
            verbose=False
        )[0]

    output = Image.fromarray(
        result.plot()[:, :, ::-1]
    )

    with col2:
        st.subheader("Detection Result")
        st.image(output, use_container_width=True)

    rows = []

    for box in result.boxes:
        rows.append({
            "Object": model.names[int(box.cls.item())],
            "Confidence": round(box.conf.item() * 100, 2)
        })

    violations = sum(
        1 for row in rows
        if row["Object"].startswith("no_")
    )

    a, b, c = st.columns(3)

    a.metric("Detected Objects", len(rows))
    b.metric("Potential Violations", violations)
    c.metric(
        "Inference Time",
        f"{result.speed['inference']:.1f} ms"
    )

    if violations > 0:
        st.warning("Potential missing safety equipment detected.")
    else:
        st.info("No missing equipment detected at this threshold.")

    st.subheader("Detection Details")

    if rows:
        df = pd.DataFrame(rows)
        df = df.rename(columns={"Confidence": "Confidence (%)"})
        st.dataframe(df, use_container_width=True)

        st.subheader("Object Distribution")
        st.bar_chart(df["Object"].value_counts())
    else:
        st.info("No objects detected.")

    buffer = io.BytesIO()
    output.save(buffer, format="PNG")

    st.download_button(
        "Download Detection Result",
        data=buffer.getvalue(),
        file_name="worksafe_result.png",
        mime="image/png"
    )

st.divider()
st.caption("WorkSafe AI | Lab Assignment 2")
st.caption("Educational prototype. Not a certified safety inspection system.")
