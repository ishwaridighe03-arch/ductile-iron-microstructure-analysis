
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="Ductile Iron Analysis",
    page_icon="🔬",
    layout="wide"
)

st.title("Automated Nodularity and Microstructure Grading")
st.subheader("Ductile Iron Microstructure Image Analysis")

st.info(
    "Proof of Concept (POC) using image processing "
    "and rule-based particle classification."
)

st.sidebar.header("Analysis Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Microstructure Image",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
)

particle_type = st.sidebar.selectbox(
    "Particle Appearance",
    ["Dark particles", "Light particles"]
)

min_area = st.sidebar.slider(
    "Minimum Particle Area",
    5, 500, 20
)

kernel_size = st.sidebar.selectbox(
    "Kernel Size",
    [3, 5, 7]
)


def load_image(file):
    image = Image.open(file).convert("RGB")
    return np.array(image)


def grayscale_conversion(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def contrast_enhancement(gray):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(gray)


def noise_removal(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


def image_thresholding(image, particle_type):
    if particle_type == "Dark particles":
        method = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    else:
        method = cv2.THRESH_BINARY + cv2.THRESH_OTSU

    _, threshold = cv2.threshold(
        image, 0, 255, method
    )
    return threshold


def morphological_processing(mask, kernel_size):
    kernel = np.ones(
        (kernel_size, kernel_size),
        np.uint8
    )

    opening = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    closing = cv2.morphologyEx(
        opening, cv2.MORPH_CLOSE, kernel
    )

    return opening, closing


def contour_detection(mask):
    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    return contours



def particle_measurement(contours, min_area):
    results = []

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = (4 * np.pi * area) / (perimeter ** 2)

        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = max(w, h) / max(min(w, h), 1)

        equivalent_diameter = np.sqrt((4 * area) / np.pi)

        if aspect_ratio > 1.5:
            morphology = "Elongated"
        elif circularity >= 0.75:
            morphology = "Spheroidal"
        else:
            morphology = "Irregular"

        M = cv2.moments(contour)

        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = x, y

        results.append({
            "Particle_ID": len(results) + 1,
            "Area": area,
            "Perimeter": perimeter,
            "Circularity": circularity,
            "Aspect_Ratio": aspect_ratio,
            "Equivalent_Diameter": equivalent_diameter,
            "Centroid_X": cx,
            "Centroid_Y": cy,
            "Morphology": morphology
        })

    return pd.DataFrame(results)



def show_image(title, image, caption=None):
    st.markdown(f"**{title}**")
    st.image(image, use_container_width=True)

    if caption:
        st.caption(caption)


def graph1(df):
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        df["Area"],
        df["Circularity"],
        df["Aspect_Ratio"],
        c=df["Equivalent_Diameter"],
        cmap="viridis",
        s=35
    )

    ax.set_xlabel("Area (pixels²)")
    ax.set_ylabel("Circularity")
    ax.set_zlabel("Aspect Ratio")
    ax.set_title("3D Morphological Distribution")

    return fig



def graph2(df):
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    x = df["Equivalent_Diameter"].values
    y = df["Aspect_Ratio"].values
    z = df["Circularity"].values

    if len(df) >= 4:
        xi = np.linspace(x.min(), x.max(), 30)
        yi = np.linspace(y.min(), y.max(), 30)
        X, Y = np.meshgrid(xi, yi)

        try:
            Z = griddata(
                (x, y), z, (X, Y),
                method="linear"
            )
            ax.plot_surface(
                X, Y, Z,
                cmap="viridis",
                alpha=0.8
            )
        except Exception:
            ax.scatter(x, y, z)

    else:
        ax.scatter(x, y, z)

    ax.set_xlabel("Equivalent Diameter (pixels)")
    ax.set_ylabel("Aspect Ratio")
    ax.set_zlabel("Circularity")
    ax.set_title("3D Circularity Response Surface")

    return fig



def graph3(df):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    columns = [
        "Area",
        "Circularity",
        "Aspect_Ratio",
        "Equivalent_Diameter"
    ]

    for ax, column in zip(axes.flatten(), columns):
        ax.hist(df[column], bins=15, edgecolor="black")
        ax.set_title(column.replace("_", " "))
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")

    fig.suptitle("Statistical Distribution of Particle Properties")
    fig.tight_layout()

    return fig



def graph4(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    columns = [
        "Area",
        "Circularity",
        "Aspect_Ratio"
    ]

    for ax, column in zip(axes, columns):
        df.boxplot(
            column=column,
            by="Morphology",
            ax=ax
        )
        ax.set_title(column.replace("_", " "))
        ax.set_xlabel("Morphology")
        ax.set_ylabel(column)

    fig.suptitle("Morphological Property Comparison")
    plt.tight_layout()

    return fig



def graph5(df):
    columns = [
        "Area",
        "Circularity",
        "Aspect_Ratio",
        "Equivalent_Diameter"
    ]

    axes = pd.plotting.scatter_matrix(
        df[columns],
        figsize=(10, 10),
        diagonal="hist",
        alpha=0.7
    )

    fig = axes[0, 0].get_figure()
    fig.suptitle("Pairwise Morphology Relationships", y=1.02)
    fig.tight_layout()

    return fig



if uploaded_file is not None:

    st.subheader("Uploaded Microstructure Image")

    if st.button("Analyse Image"):

        with st.spinner("Processing your image..."):

            # Step 1: Load image
            original = load_image(uploaded_file)

            # Step 2: Convert to grayscale
            gray = grayscale_conversion(original)

            # Step 3: Enhance contrast
            enhanced = contrast_enhancement(gray)

            # Step 4: Remove noise
            blurred = noise_removal(enhanced)

            # Step 5: Apply thresholding
            threshold = image_thresholding(
                blurred, particle_type
            )

            # Step 6: Morphological processing
            opening, final_mask = morphological_processing(
                threshold, kernel_size
            )

            # Step 7: Detect contours
            contours = contour_detection(final_mask)

            # Step 8: Measure particles
            df = particle_measurement(contours, min_area)

            # Draw detected contours
            detected = original.copy()

            valid_contours = [
                c for c in contours
                if cv2.contourArea(c) >= min_area
            ]

            cv2.drawContours(
                detected,
                valid_contours,
                -1,
                (255, 0, 0),
                2
            )

        st.success("Image processing completed!")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Processing Stages",
            "Particle Results",
            "Five Graphs",
            "Download Results"
        ])

        with tab1:
            st.header("Image Processing Stages")

            col1, col2 = st.columns(2)

            with col1:
                show_image("1. Original Image", original)
                show_image("3. Contrast Enhanced", enhanced)
                show_image("5. Threshold Image", threshold)
                show_image("7. Final Segmentation Mask", final_mask)

            with col2:
                show_image("2. Grayscale Image", gray)
                show_image("4. Noise Removed", blurred)
                show_image("6. Morphological Opening", opening)
                show_image("8. Detected Particles", detected)

        with tab2:
            st.header("Particle Measurement Results")

            if not df.empty:

                st.metric("Total Detected Particles", len(df))

                st.subheader("Particle Classification")

                counts = df["Morphology"].value_counts()

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Spheroidal",
                    int(counts.get("Spheroidal", 0))
                )

                col2.metric(
                    "Elongated",
                    int(counts.get("Elongated", 0))
                )

                col3.metric(
                    "Irregular",
                    int(counts.get("Irregular", 0))
                )

                st.subheader("Particle Measurement Table")
                st.dataframe(df, use_container_width=True)

            else:
                st.warning(
                    "No particles were detected. Try changing "
                    "the minimum area or particle appearance setting."
                )

        with tab3:
            st.header("Five Graphical Results")

            if len(df) >= 1:

                st.subheader("Graph 1: 3D Morphological Distribution")
                st.pyplot(graph1(df))

                st.subheader("Graph 2: 3D Circularity Response Surface")
                st.pyplot(graph2(df))

                st.subheader("Graph 3: Statistical Distribution")
                st.pyplot(graph3(df))

                st.subheader("Graph 4: Morphology Boxplots")
                if df["Morphology"].nunique() >= 1:
                    st.pyplot(graph4(df))

                st.subheader("Graph 5: Pairwise Morphology Relationships")
                st.pyplot(graph5(df))

            else:
                st.warning(
                    "Graphs cannot be generated because no particles "
                    "were detected."
                )

        with tab4:
            st.header("Download Analysis Results")

            if not df.empty:

                csv_data = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Particle Results (CSV)",
                    data=csv_data,
                    file_name="particle_results.csv",
                    mime="text/csv"
                )

            detected_image = Image.fromarray(detected)
            image_buffer = BytesIO()
            detected_image.save(image_buffer, format="PNG")

            st.download_button(
                "Download Detected Image",
                data=image_buffer.getvalue(),
                file_name="detected_particles.png",
                mime="image/png"
            )

            mask_image = Image.fromarray(final_mask)
            mask_buffer = BytesIO()
            mask_image.save(mask_buffer, format="PNG")

            st.download_button(
                "Download Segmentation Mask",
                data=mask_buffer.getvalue(),
                file_name="segmentation_mask.png",
                mime="image/png"
            )

else:
    st.info(
        "Please upload a microstructure image using the "
        "upload option in the left sidebar."
    )
