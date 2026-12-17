"""Lunglens — interactive viewer for the CS406 chest radiograph experiments."""

from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from rsna.common import checkpoint_path, digest, read_json

BASE = Path(__file__).resolve().parent
SAMPLE = next((BASE / "runs/rsna_val_v8/examples").glob("M0_*_original.jpg"), None)
LABELS = {
    "raw": "Ảnh gốc",
    "he": "Cân bằng histogram",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "wavelet": "Wavelet",
    "homomorphic": "Lọc đồng hình",
}
MODES = ["Ảnh gốc", "Sau xử lý", "Kết quả"]


@st.cache_resource(show_spinner=False)
def load_model(path, expected_hash):
    from ultralytics import YOLO

    if digest(path) != expected_hash:
        raise ValueError("Checkpoint changed")
    return YOLO(str(path))


def method_code(run):
    parts = run.name.split("_")
    return ".".join(parts[:2]) if parts[0] == "M6" else parts[0]


def method_label(run):
    steps = read_json(run / "run.json")["preprocess"]
    if not isinstance(steps, list):
        steps = [steps]
    names = [s if isinstance(s, str) else s["name"] for s in steps]
    return f"{method_code(run)}  ·  " + " → ".join(LABELS.get(name, name) for name in names)


def decode(raw):
    # Check dimensions before allocating the full image and running FFT-based filters.
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("Image too large")
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Invalid image")
    return gray


def analyse(gray, run, threshold, device):
    from infer import predict_image

    info = read_json(run / "run.json")
    model = load_model(checkpoint_path(run), info["checkpoint_sha256"])
    start = perf_counter()
    processed, annotated, count = predict_image(model, gray, info, threshold, device)
    return processed, annotated, count, round((perf_counter() - start) * 1000)


def confidence(run, label, slot):
    default = read_json(run / "val/metrics.json")["confidence"]
    with st.container(key=f"threshold_{slot}", gap=None):
        caption = st.empty()
        percent = st.slider(
            label, 0.1, 100.0, max(0.1, round(default * 100, 1)), 0.1,
            key=f"conf_{slot}_{run.name}", label_visibility="collapsed",
        )
        caption.html(f'<div class="ll-threshold">{label}<b>{percent:g}%</b></div>')
    return percent / 100


@st.dialog("Xem ảnh", width="large")
def expand_image(image, caption):
    st.image(image, channels="BGR" if image.ndim == 3 else "RGB",
             width="stretch", caption=caption, output_format="PNG")


def viewer(gray, filename, methods, results):
    with st.container(key="viewer"):
        mode = MODES[0]
        if results:
            mode = st.segmented_control(
                "Chế độ xem", MODES, default=MODES[2], required=True, key="view_mode",
                label_visibility="collapsed", width="stretch",
            )
        images = [gray] if mode == MODES[0] else [
            result[0 if mode == MODES[1] else 1] for result in results
        ]
        panes = st.columns(len(images), gap="small") if len(images) > 1 else [st.container(gap=None)]
        for i, (pane, image) in enumerate(zip(panes, images)):
            title = mode if len(images) == 1 else method_label(methods[i])
            with pane:
                with st.container(key=f"film_{i}", gap=None):
                    if len(images) == 1:
                        st.html(f'<span class="ll-tag"><i></i>{escape(title)}</span>')
                    st.image(image, channels="BGR" if image.ndim == 3 else "RGB",
                             width="stretch", output_format="PNG", alt=title)
                with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
                    name = filename if mode == MODES[0] else method_label(methods[i])
                    meta = f"{image.shape[1]} × {image.shape[0]} px"
                    if mode == MODES[2]:
                        meta = f"{results[i][2]} vùng vượt ngưỡng · {results[i][3]} ms"
                    st.html(f'<div class="ll-file"><strong>{escape(name)}</strong><span>{meta}</span></div>')
                    if st.button("", icon=":material/open_in_full:", key=f"zoom_{i}", help="Phóng to ảnh"):
                        expand_image(image, name)
                    st.download_button(
                        "", cv2.imencode(".png", image)[1].tobytes(),
                        file_name=f"Lunglens-{methods[i].name}-{MODES.index(mode)}.png",
                        mime="image/png", key=f"save_{i}", on_click="ignore",
                        icon=":material/download:", help="Tải ảnh đang xem",
                    )
        if mode == MODES[2]:
            if any(result[2] for result in results):
                st.caption("Khung màu cam đánh dấu vùng nghi ngờ. Điểm bên cạnh là độ tin cậy của mô hình.")
            else:
                st.caption("Không có vùng nào vượt ngưỡng đã chọn. Kết quả này không loại trừ bệnh.")


def navigation():
    with st.container(key="navigation", horizontal=True, vertical_alignment="center", wrap=False):
        logo = b64encode((BASE / "ui/lungs.svg").read_bytes()).decode()
        st.html(f'<div class="ll-brand"><img src="data:image/svg+xml;base64,{logo}" alt="">'
                '<span>Lunglens</span>'
                '<small>CS406.R11</small></div>')
        with st.popover("Hướng dẫn", icon=":material/menu_book:", type="tertiary"):
            st.markdown("**Cách sử dụng Lunglens**")
            st.markdown(
                "1. Dùng ảnh mẫu RSNA hoặc tải ảnh X-quang đã khử định danh.\n"
                "2. Chọn phương pháp xử lý. Bật **So sánh** để thử hai phương pháp trên cùng ảnh.\n"
                "3. Chọn **Phân tích ảnh**. Chuyển giữa ảnh gốc, ảnh sau xử lý và kết quả để đối chiếu."
            )
            st.caption("Ngưỡng thấp hơn có thể hiện thêm khung nhưng cũng tăng báo nhầm. "
                       "Sau khi thay đổi thiết lập, hãy bấm phân tích lại.")
            st.markdown("[Tài liệu đồ án · CS406.R11](https://github.com/Azure1709/CS406#readme)")
        with st.popover("Cài đặt", icon=":material/settings:", type="tertiary"):
            st.markdown("**Cài đặt nâng cao**")
            root = st.text_input("Thư mục mô hình", "runs/m06")
            device = st.text_input("Thiết bị", "cpu", help="Dùng cpu trên Cloud. Chọn 0 nếu máy có GPU CUDA.")
    return Path(root), device.strip()


def main():
    st.set_page_config(page_title="Lunglens", page_icon=":material/pulmonology:", layout="wide")
    st.html(BASE / "ui/style.css")
    root, device = navigation()
    st.html('<div class="ll-intro"><h1>Phát hiện vùng mờ phổi trên ảnh X-quang với YOLO</h1>'
            '<p>Dùng ảnh mẫu hoặc tải ảnh lên để so sánh các phương pháp xử lý ảnh.</p></div>')
    runs = sorted(p.parent for p in root.glob("M*/run.json") if (p.parent / "val/metrics.json").is_file())
    if not runs:
        st.error("Không tìm thấy cấu hình mô hình. Kiểm tra thư mục trong Cài đặt.")
        return

    with st.container(key="workspace"):
        preview, controls = st.columns([1.7, 1], gap="medium")
    with controls, st.container(key="controls"):
        st.html('<h2 class="ll-panel-title">Thiết lập phân tích</h2>')
        with st.container(key="upload"):
            uploaded = st.file_uploader(
                "Chọn ảnh X-quang", type=["png", "jpg", "jpeg"], max_upload_size=10,
                label_visibility="collapsed",
            )
        st.html('<div class="ll-privacy">Chỉ sử dụng ảnh đã xóa thông tin cá nhân.</div>')
        st.html('<div class="ll-rule"></div>')
        first = st.selectbox("Phương pháp xử lý", runs, format_func=method_label, key="first")
        methods = [first]
        if len(runs) > 1 and st.toggle("So sánh hai phương pháp", key="compare"):
            others = [p for p in runs if p != first]
            index = next((i for i, run in enumerate(others) if run.name == "M4"), 0)
            methods.append(st.selectbox("Phương pháp thứ hai", others, index=index, format_func=method_label))
        thresholds = [
            confidence(run, "Ngưỡng tin cậy" if len(methods) == 1 else f"Ngưỡng tin cậy · {method_code(run)}", i)
            for i, run in enumerate(methods)
        ]
        run_analysis = st.button("Phân tích ảnh", type="primary", icon=":material/center_focus_strong:",
                                 width="stretch", disabled=uploaded is None and not SAMPLE)
    st.html('<div class="ll-note"><span>Chỉ dùng cho học tập, không dùng để chẩn đoán y khoa.</span></div>')

    with preview:
        if uploaded is None and not SAMPLE:
            st.info("Tải ảnh X-quang để bắt đầu.")
            return
        raw = uploaded.getvalue() if uploaded is not None else SAMPLE.read_bytes()
        filename = uploaded.name if uploaded is not None else "Ảnh mẫu RSNA"
        signature = (sha256(raw).digest(), methods, thresholds, device)
        if st.session_state.get("signature") != signature:
            st.session_state.pop("results", None)
            st.session_state.signature = signature
        try:
            gray = decode(raw)
        except (ValueError, OSError, Image.DecompressionBombError, cv2.error):
            st.error("Không đọc được ảnh. Hãy chọn tệp PNG hoặc JPEG hợp lệ, tối đa 16 triệu điểm ảnh.")
            return
        if run_analysis:
            st.session_state.pop("results", None)
            st.session_state.view_mode = MODES[2]
            try:
                with st.spinner("Đang phân tích ảnh…"):
                    st.session_state.results = [
                        analyse(gray, run, threshold, device) for run, threshold in zip(methods, thresholds)
                    ]
            except (OSError, RuntimeError, ValueError, KeyError, cv2.error):
                st.error("Không thể phân tích. Kiểm tra trọng số, cấu hình và thiết bị trong Cài đặt.")
        viewer(gray, filename, methods, st.session_state.get("results"))


if __name__ == "__main__":
    main()
