
import streamlit as st
import tempfile
from pathlib import Path
from PIL import Image
import pandas as pd

from src.inference.pipeline import InspectionPipeline
from src.data.history import (
    initialize_database,
    save_inspection,
    get_inspection_history
)

# -------------------------------
# Page configuration
# -------------------------------

st.set_page_config(
    page_title="VisionInspect AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 VisionInspect AI")
st.caption(
    "Manufacturing Defect Detection and Quality Inspection "
    "| Research Prototype"
)

# -------------------------------
# Initialize database and models
# -------------------------------

initialize_database()


@st.cache_resource
def load_pipeline():
    return InspectionPipeline()


try:
    pipeline = load_pipeline()
    st.success("U-Net and PatchCore models loaded successfully.")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# -------------------------------
# Navigation tabs
# -------------------------------

inspection_tab, history_tab, analytics_tab = st.tabs(
    ["🔍 New Inspection", "📋 Inspection History", "📊 Analytics"]
)


# ==================================================
# TAB 1: NEW INSPECTION
# ==================================================

with inspection_tab:

    st.header("Product Inspection")

    uploaded_file = st.file_uploader(
        "Upload a product image",
        type=["png", "jpg", "jpeg"],
        key="inspection_upload"
    )

    category = st.selectbox(
        "Select product category",
        ["bottle"],
        help="Currently, trained models support the bottle category."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Original product image",
            width=350
        )

        if st.button("Run AI Inspection", type="primary"):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix
                ) as temp:
                    temp.write(uploaded_file.getvalue())
                    temp_path = temp.name

                with st.spinner("Running U-Net and PatchCore..."):
                    result = pipeline.inspect(temp_path)

                unet = result["unet"]
                patchcore = result["patchcore"]
                qc = result["qc"]

                # Save actual provisional QC decision
                record_id = save_inspection(
                    filename=uploaded_file.name,
                    category=category,
                    unet_defect_area=unet["defect_area_ratio"],
                    patchcore_anomaly_score=patchcore["anomaly_score"],
                    patchcore_defect_area=patchcore["defect_area_ratio"],
                    decision=qc["decision"]
                )

                st.session_state["last_inspection"] = {
                    "result": result,
                    "filename": uploaded_file.name,
                    "record_id": record_id
                }

                st.success(
                    f"Inspection completed and saved! Record ID: {record_id}"
                )

            except Exception as e:
                st.error(f"Inspection failed: {e}")

            finally:
                if temp_path:
                    Path(temp_path).unlink(missing_ok=True)

    # Display most recently completed inspection
    if "last_inspection" in st.session_state:

        saved = st.session_state["last_inspection"]
        result = saved["result"]

        st.divider()
        st.header("Inspection Results")

        st.caption(
            f'File: {saved["filename"]} | '
            f'Record ID: {saved["record_id"]}'
        )

        # -------------------------------
        # QC Decision
        # -------------------------------

        st.subheader("Quality Control Decision")

        qc = result["qc"]
        decision = qc["decision"]

        if decision == "PASS":
            st.success(f"QC Decision: {decision}")

        elif decision == "REVIEW":
            st.warning(f"QC Decision: {decision}")

        elif decision == "REWORK":
            st.warning(f"QC Decision: {decision}")

        elif decision == "REJECT":
            st.error(f"QC Decision: {decision}")

        st.write("**Reason:**")

        for reason in qc["reasons"]:
            st.write(f"- {reason}")

        st.caption(
            "Provisional research rules. Final quality decisions "
            "require validation and human review."
        )

        # -------------------------------
        # U-Net
        # -------------------------------

        st.divider()
        st.subheader("1. U-Net Segmentation")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                result["unet"]["overlay"],
                caption="U-Net defect overlay",
                width="stretch"
            )

        with col2:
            st.image(
                result["unet"]["probability_map"],
                caption="U-Net probability map",
                clamp=True,
                width="stretch"
            )

        st.metric(
            "U-Net predicted defect area",
            f'{result["unet"]["defect_area_ratio"]:.2%}'
        )

        # -------------------------------
        # PatchCore
        # -------------------------------

        st.divider()
        st.subheader("2. PatchCore Anomaly Detection")

        col3, col4 = st.columns(2)

        with col3:
            st.image(
                result["patchcore"]["overlay"],
                caption="PatchCore anomaly overlay",
                width="stretch"
            )

        with col4:
            st.image(
                result["patchcore"]["anomaly_map"],
                caption="PatchCore anomaly map",
                clamp=True,
                width="stretch"
            )

        col5, col6 = st.columns(2)

        col5.metric(
            "PatchCore anomaly score",
            f'{result["patchcore"]["anomaly_score"]:.4f}'
        )

        col6.metric(
            "PatchCore predicted anomalous area",
            f'{result["patchcore"]["defect_area_ratio"]:.2%}'
        )

        st.info(
            "Anomaly scores and predicted areas are model outputs. "
            "They do not directly represent physical damage severity."
        )


# ==================================================
# TAB 2: INSPECTION HISTORY
# ==================================================

with history_tab:

    st.header("Inspection History")

    records = get_inspection_history(limit=500)

    if records:

        df = pd.DataFrame(records)

        st.metric("Total saved inspections", len(df))

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download inspection history CSV",
            data=csv_data,
            file_name="visioninspect_inspection_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No inspection records found yet.")


# ==================================================
# TAB 3: ANALYTICS
# ==================================================

with analytics_tab:

    st.header("Inspection Analytics")

    records = get_inspection_history(limit=500)

    if records:

        df = pd.DataFrame(records)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total inspections", len(df))

        col2.metric(
            "Average U-Net defect area",
            f'{df["unet_defect_area"].mean():.2%}'
        )

        col3.metric(
            "Average PatchCore anomaly score",
            f'{df["patchcore_anomaly_score"].mean():.4f}'
        )

        st.subheader("U-Net defect area by inspection")

        chart_df = df.set_index("id")[["unet_defect_area"]]
        st.line_chart(chart_df)

        st.subheader("PatchCore anomaly score by inspection")

        chart_df = df.set_index("id")[["patchcore_anomaly_score"]]
        st.line_chart(chart_df)

        st.subheader("Inspection decisions")

        st.bar_chart(df["decision"].value_counts())

    else:
        st.info(
            "Complete an inspection to start generating analytics."
        )
