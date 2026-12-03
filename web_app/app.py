
from pathlib import Path
from io import BytesIO
from datetime import datetime
from collections import Counter
import json

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

from modules.otsu_module import run_otsu
from modules.unet_module import run_unet
from modules.caption_vqa import run_captioning, run_vqa


# =========================================
# 1. CONFIGURATION
# =========================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

YOLO_PATH = MODEL_DIR / "yolo_best.pt"
UNET_PATH = MODEL_DIR / "unet_best.pth"

st.set_page_config(
    page_title="Industrial Defect Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================
# 2. CUSTOM CSS
# =========================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.header {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 25px;
    border-radius: 14px;
    color: white;
    margin-bottom: 20px;
}

.header h1 {
    color: white;
    font-size: 30px;
}

.header p {
    color: #e0edf5;
}

section[data-testid="stSidebar"] {
    background-color: #edf2f7;
}

[data-testid="stMetric"] {
    background: white;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #e3e9f0;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# 3. HEADER
# =========================================

st.markdown("""
<div class="header">
    <h1>🔍 Industrial Surface Defect Inspection</h1>
    <p>
        Hệ thống phát hiện và phân vùng lỗi bề mặt công nghiệp
        bằng xử lý ảnh và học sâu.
    </p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.info("**OTSU**\n\nPhân ngưỡng ảnh tự động")

with c2:
    if YOLO_PATH.exists():
        st.success("**YOLOv8**\n\nModel Available")
    else:
        st.error("**YOLOv8**\n\nModel Not Found")

with c3:
    if UNET_PATH.exists():
        st.success("**U-NET**\n\nModel Available")
    else:
        st.error("**U-NET**\n\nModel Not Found")

st.divider()


# =========================================
# 4. SIDEBAR
# =========================================

st.sidebar.title("⚙️ PROCESSING SETTINGS")

method = st.sidebar.selectbox(
    "Chọn phương pháp xử lý",
    [
        "Otsu (Baseline)",
        "YOLOv8 (Detection)",
        "U-Net (Segmentation)",
        "YOLOv8 + U-Net (Both)"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Otsu Settings")

blur = st.sidebar.selectbox(
    "Gaussian Blur",
    [0, 3, 5, 7],
    index=2
)

polarity = st.sidebar.selectbox(
    "Polarity",
    ["dark", "bright", "both"]
)

st.sidebar.divider()

st.sidebar.subheader("YOLO Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.05,
    0.95,
    0.25,
    0.05
)

st.sidebar.divider()

st.sidebar.subheader("Model Status")

st.sidebar.write(
    "YOLOv8:",
    "🟢 Available" if YOLO_PATH.exists()
    else "🔴 Not Found"
)

st.sidebar.write(
    "U-Net:",
    "🟢 Available" if UNET_PATH.exists()
    else "🔴 Not Found"
)


# =========================================
# 5. HELPER FUNCTIONS
# =========================================

def image_to_bytes(image):

    buffer = BytesIO()

    if isinstance(image, Image.Image):
        pil_image = image
    else:
        pil_image = Image.fromarray(
            np.asarray(image)
        )

    pil_image.save(buffer, format="PNG")

    return buffer.getvalue()


def display_statistics(statistics):

    rows = []

    for name, values in statistics.items():

        rows.append({
            "Class": name,
            "Pixels": values["pixels"],
            "Percentage (%)": values["percentage"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


def display_class_legend():

    colors = {
        "Background": "#000000",
        "In": "#FF0000",
        "Pa": "#00FF00",
        "Sc": "#0000FF"
    }

    st.subheader("🎨 Class Legend")

    cols = st.columns(4)

    for col, (name, color) in zip(cols, colors.items()):

        with col:

            st.markdown(
                f"""
                <div style="
                    display:flex;
                    align-items:center;
                    gap:8px;
                    background:white;
                    padding:10px;
                    border-radius:8px;
                    border:1px solid #ddd;
                ">
                    <div style="
                        width:16px;
                        height:16px;
                        background:{color};
                        border:1px solid #888;
                    "></div>
                    <b>{name}</b>
                </div>
                """,
                unsafe_allow_html=True
            )


# =========================================
# 6. MODEL FUNCTIONS
# =========================================

def run_yolo_branch(image):

    if not YOLO_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy YOLO model: {YOLO_PATH}"
        )

    from modules.yolo_module import run_yolo

    annotated, detections = run_yolo(
        image,
        YOLO_PATH,
        confidence
    )

    return annotated, detections


def run_unet_branch(image):

    if not UNET_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy U-Net checkpoint: {UNET_PATH}"
        )

    return run_unet(
        image,
        UNET_PATH
    )


# =========================================
# 7. JSON REPORT
# =========================================

def create_report(
    image,
    yolo_result=None,
    unet_result=None,
    errors=None,
    caption_result=None,
    vqa_result=None
):

    report = {
        "project": "Industrial Surface Defect Inspection",

        "created_at": datetime.now().isoformat(),

        "image": {
            "width": image.width,
            "height": image.height
        },

        "models": {},

        "errors": {
            "YOLOv8": None,
            "U-Net": None
        },

        "captioning": None,

        "vqa": None
    }

    if yolo_result is not None:

        _, detections = yolo_result

        report["models"]["YOLOv8"] = {
            "status": "success",
            "confidence_threshold": confidence,
            "total_detections": len(detections),
            "detections": detections
        }

    if unet_result is not None:

        report["models"]["U-Net"] = {
            "status": "success",
            "statistics": unet_result["statistics"],
            "total_classes": len(unet_result["statistics"])
        }

    if errors is not None:

        report["errors"] = errors

    if caption_result is not None:

        report["captioning"] = caption_result

    if vqa_result is not None:

        report["vqa"] = vqa_result

    return report


# =========================================
# 8. IMAGE UPLOAD
# =========================================

st.subheader("📤 Upload Industrial Image")

uploaded_file = st.file_uploader(
    "Chọn ảnh bề mặt công nghiệp",
    type=["png", "jpg", "jpeg", "bmp"]
)


# =========================================
# 9. MAIN PROCESSING
# =========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.success("Ảnh đã được tải lên thành công!")

        st.divider()

        # Initialize results

        yolo_result = None
        unet_result = None

        yolo_error = None
        unet_error = None

        caption_result = None
        vqa_result = None

        # =====================================
        # INPUT IMAGE
        # =====================================

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("📷 Input Image")

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"Image size: {image.width} × {image.height} pixels"
            )

        with col2:

            st.subheader("⚙️ Processing Configuration")

            st.write("**Selected method:**", method)

            st.write("**Image format:** RGB")

            st.write(
                "**Image dimensions:**",
                f"{image.width} × {image.height}"
            )

            st.write(
                "**Confidence:**",
                confidence
            )

        st.divider()

        # =====================================
        # OTSU
        # =====================================

        if method == "Otsu (Baseline)":

            st.header("Otsu Segmentation")

            with st.spinner("Otsu đang xử lý ảnh..."):

                result = run_otsu(
                    image,
                    polarity=polarity,
                    blur=blur
                )

            st.success("Otsu completed!")

            if polarity == "both":

                c1, c2 = st.columns(2)

                with c1:

                    st.image(
                        result["bright"],
                        caption="Otsu Bright Mask",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Bright Mask",
                        image_to_bytes(result["bright"]),
                        "otsu_bright.png",
                        "image/png"
                    )

                with c2:

                    st.image(
                        result["dark"],
                        caption="Otsu Dark Mask",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Dark Mask",
                        image_to_bytes(result["dark"]),
                        "otsu_dark.png",
                        "image/png"
                    )

            else:

                st.image(
                    result["mask"],
                    caption="Otsu Mask",
                    use_container_width=True
                )

                st.download_button(
                    "Download Mask",
                    image_to_bytes(result["mask"]),
                    "otsu_mask.png",
                    "image/png"
                )

            st.metric(
                "Otsu Threshold",
                f"{result['threshold']:.2f}"
            )

        # =====================================
        # YOLO ONLY
        # =====================================

        elif method == "YOLOv8 (Detection)":

            st.header("🎯 YOLOv8 Detection")

            with st.spinner("YOLOv8 đang phát hiện lỗi..."):

                yolo_result = run_yolo_branch(image)

            annotated, detections = yolo_result

            st.success(
                f"Detection completed: {len(detections)} object(s)"
            )

            st.image(
                annotated,
                caption="YOLOv8 Detection Result",
                use_container_width=True
            )

            st.metric(
                "Total Detections",
                len(detections)
            )

            if detections:

                st.subheader("Detection Details")

                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "Không phát hiện đối tượng vượt ngưỡng confidence."
                )

            st.download_button(
                "Download YOLO Image",
                image_to_bytes(annotated),
                "yolo_detection.png",
                "image/png"
            )

        # =====================================
        # U-NET ONLY
        # =====================================

        elif method == "U-Net (Segmentation)":

            st.header("🧩 U-Net Segmentation")

            with st.spinner("U-Net đang phân vùng ảnh..."):

                unet_result = run_unet_branch(image)

            st.success("U-Net segmentation completed!")

            c1, c2 = st.columns(2)

            with c1:

                st.image(
                    unet_result["colored_mask"],
                    caption="U-Net Predicted Mask",
                    use_container_width=True
                )

                st.download_button(
                    "Download Mask",
                    image_to_bytes(
                        unet_result["colored_mask"]
                    ),
                    "unet_mask.png",
                    "image/png"
                )

            with c2:

                st.image(
                    unet_result["overlay"],
                    caption="U-Net Overlay",
                    use_container_width=True
                )

                st.download_button(
                    "Download Overlay",
                    image_to_bytes(
                        unet_result["overlay"]
                    ),
                    "unet_overlay.png",
                    "image/png"
                )

            st.subheader("Segmentation Statistics")

            display_statistics(
                unet_result["statistics"]
            )

            percentages = {
                name: values["percentage"]
                for name, values
                in unet_result["statistics"].items()
            }

            st.subheader("Class Distribution")

            st.bar_chart(percentages)

            display_class_legend()

        # =====================================
        # YOLO + U-NET
        # =====================================

        else:

            st.header("🔬 Dual Model Inspection")

            st.info(
                "YOLOv8 và U-Net xử lý đồng thời trên cùng một ảnh đầu vào."
            )

            # YOLO branch

            with st.spinner("YOLOv8 đang xử lý..."):

                try:

                    yolo_result = run_yolo_branch(image)

                except Exception as error:

                    yolo_error = str(error)

            # U-Net branch

            with st.spinner("U-Net đang xử lý..."):

                try:

                    unet_result = run_unet_branch(image)

                except Exception as error:

                    unet_error = str(error)

            col1, col2 = st.columns(2, gap="large")

            # =================================
            # YOLO RESULT
            # =================================

            with col1:

                st.subheader("🎯 YOLOv8 Detection")

                if yolo_result is not None:

                    annotated, detections = yolo_result

                    st.success(
                        f"{len(detections)} object(s) detected"
                    )

                    st.image(
                        annotated,
                        caption="YOLOv8 Result",
                        use_container_width=True
                    )

                    st.metric(
                        "Total Detections",
                        len(detections)
                    )

                    if detections:

                        st.dataframe(
                            pd.DataFrame(detections),
                            use_container_width=True,
                            hide_index=True
                        )

                    else:

                        st.info("Không phát hiện đối tượng.")

                    st.download_button(
                        "Download YOLO Image",
                        image_to_bytes(annotated),
                        "yolo_detection.png",
                        "image/png",
                        use_container_width=True
                    )

                else:

                    st.error(f"YOLOv8 Error: {yolo_error}")

            # =================================
            # U-NET RESULT
            # =================================

            with col2:

                st.subheader("🧩 U-Net Segmentation")

                if unet_result is not None:

                    st.success("Segmentation completed!")

                    st.image(
                        unet_result["overlay"],
                        caption="U-Net Overlay",
                        use_container_width=True
                    )

                    st.image(
                        unet_result["colored_mask"],
                        caption="U-Net Mask",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download U-Net Mask",
                        image_to_bytes(
                            unet_result["colored_mask"]
                        ),
                        "unet_mask.png",
                        "image/png",
                        use_container_width=True
                    )

                    st.download_button(
                        "Download U-Net Overlay",
                        image_to_bytes(
                            unet_result["overlay"]
                        ),
                        "unet_overlay.png",
                        "image/png",
                        use_container_width=True
                    )

                else:

                    st.error(f"U-Net Error: {unet_error}")

            # =================================
            # COMBINED STATISTICS
            # =================================

            st.divider()

            st.header("📊 Combined Inspection Report")

            if yolo_result is not None:

                st.subheader("YOLOv8 Statistics")

                if yolo_result[1]:

                    st.dataframe(
                        pd.DataFrame(yolo_result[1]),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info("YOLOv8 không phát hiện đối tượng.")

            if unet_result is not None:

                st.subheader("U-Net Statistics")

                display_statistics(
                    unet_result["statistics"]
                )

                percentages = {
                    name: values["percentage"]
                    for name, values
                    in unet_result["statistics"].items()
                }

                st.bar_chart(percentages)

                display_class_legend()

            if yolo_result and unet_result:

                st.success("Cả hai mô hình xử lý thành công!")

            elif yolo_result or unet_result:

                st.warning(
                    "Một mô hình thành công, mô hình còn lại gặp lỗi."
                )

            else:

                st.error("Cả hai mô hình đều xử lý thất bại.")

        # =====================================
        # 10. IMAGE CAPTIONING
        # =====================================

        st.divider()

        st.header("📝 Image Captioning")

        st.write(
            "Tự động tạo mô tả ảnh bằng BLIP hoặc sử dụng "
            "kết quả phân tích từ YOLOv8 và U-Net khi cần."
        )

        if st.button(
            "✨ Generate Image Caption",
            use_container_width=True
        ):

            with st.spinner(
                "Đang tạo mô tả ảnh..."
            ):

                caption_result = run_captioning(
                    image,
                    yolo_detections=(
                        yolo_result[1]
                        if yolo_result is not None
                        else None
                    ),
                    unet_statistics=(
                        unet_result["statistics"]
                        if unet_result is not None
                        else None
                    )
                )

            st.session_state["caption_result"] = caption_result

        # Display caption

        if "caption_result" in st.session_state:

            caption_result = st.session_state["caption_result"]

            st.subheader("Caption Result")

            if caption_result["source"] == "BLIP":

                st.success("Caption generated using BLIP AI.")

            else:

                st.warning(
                    "BLIP không khả dụng. Hệ thống sử dụng Fallback."
                )

            st.write(caption_result["text"])

            st.caption(
                f"Source: {caption_result['source']}"
            )

            if caption_result.get("error"):

                with st.expander("Captioning Error Details"):

                    st.code(
                        caption_result["error"]
                    )

        # =====================================
        # 11. VISUAL QUESTION ANSWERING
        # =====================================

        st.divider()

        st.header("💬 Visual Question Answering (VQA)")

        st.write(
            "Đặt câu hỏi về ảnh và nhận câu trả lời "
            "từ BLIP VQA hoặc cơ chế Fallback."
        )

        question = st.text_input(
            "Nhập câu hỏi về ảnh:",
            placeholder=(
                "Ví dụ: How many defects are detected?"
            ),
            key="vqa_question"
        )

        st.caption(
            "Ví dụ: How many defects are detected? "
            "| What defect types are present? "
            "| Lớp In chiếm bao nhiêu phần trăm?"
        )

        if st.button(
            "🔍 Ask Question",
            use_container_width=True
        ):

            if not question.strip():

                st.warning("Vui lòng nhập câu hỏi.")

            else:

                with st.spinner(
                    "Đang phân tích câu hỏi..."
                ):

                    vqa_result = run_vqa(
                        image,
                        question,
                        yolo_detections=(
                            yolo_result[1]
                            if yolo_result is not None
                            else None
                        ),
                        unet_statistics=(
                            unet_result["statistics"]
                            if unet_result is not None
                            else None
                        )
                    )

                st.session_state["vqa_result"] = {
                    "question": question,
                    **vqa_result
                }

        # Display VQA answer

        if "vqa_result" in st.session_state:

            answer = st.session_state["vqa_result"]

            st.subheader("💡 Answer")

            st.markdown(
                f"**Question:** {answer['question']}"
            )

            if answer["source"] == "BLIP":

                st.success("Answered using BLIP VQA.")

            else:

                st.warning(
                    "BLIP VQA không khả dụng. "
                    "Hệ thống sử dụng Fallback."
                )

            st.info(answer["text"])

            st.caption(
                f"Source: {answer['source']}"
            )

            if answer.get("error"):

                with st.expander("VQA Error Details"):

                    st.code(
                        answer["error"]
                    )

        # =====================================
        # 12. JSON EXPORT
        # =====================================

        st.divider()

        st.header("📥 Export Inspection Report")

        current_caption = st.session_state.get(
            "caption_result"
        )

        current_vqa = st.session_state.get(
            "vqa_result"
        )

        report = create_report(
            image,
            yolo_result=yolo_result,
            unet_result=unet_result,
            errors={
                "YOLOv8": yolo_error,
                "U-Net": unet_error
            },
            caption_result=current_caption,
            vqa_result=current_vqa
        )

        st.download_button(
            label="⬇️ Download JSON Report",
            data=json.dumps(
                report,
                ensure_ascii=False,
                indent=4
            ),
            file_name="inspection_report.json",
            mime="application/json",
            use_container_width=True
        )

        with st.expander("Preview JSON Report"):

            st.json(report)

    except Exception as error:

        st.error(
            f"Processing error: {error}"
        )

        with st.expander("Error Details"):

            st.exception(error)

else:

    st.info(
        "👆 Vui lòng tải ảnh lên để bắt đầu kiểm tra."
    )

    st.markdown("""
    ### 📖 Hướng dẫn sử dụng

    1. Chọn phương pháp xử lý ở thanh bên trái.
    2. Tải ảnh bề mặt công nghiệp lên.
    3. Xem kết quả phát hiện và phân vùng lỗi.
    4. Sử dụng Image Captioning để tạo mô tả ảnh.
    5. Sử dụng VQA để đặt câu hỏi về ảnh.
    6. Tải báo cáo JSON tổng hợp.
    """)


# =========================================
# 13. FOOTER
# =========================================

st.divider()

st.markdown("""
<div class="footer">
    Industrial Surface Defect Inspection
    <br>
    Member 5 | Baseline Segmentation & Web Application
</div>
""", unsafe_allow_html=True)
