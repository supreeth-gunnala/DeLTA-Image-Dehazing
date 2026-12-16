"""Streamlit web application for DeLTA Image Dehazing (MCGA-Net)."""

from __future__ import annotations

import io
from pathlib import Path
import sys

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app_utils import (
    compute_pair_metrics_from_pil,
    discover_checkpoints,
    load_csv_rows,
    run_single_image_dehaze,
)


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in the current Python environment. "
            "Install it with `pip install streamlit` to launch the web UI."
        ) from exc

    st.set_page_config(page_title="DeLTA Image Dehazing — MCGA-Net", layout="wide")
    st.sidebar.title("DeLTA Image Dehazing")
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Image Dehazing",
            "2. Model Comparison",
            "3. Metrics",
            "4. Experiment Results",
            "5. About the Project",
        ],
    )

    checkpoints = discover_checkpoints()
    ckpt_labels = [str(p) for p in checkpoints]

    if page == "1. Image Dehazing":
        st.title("Single-Image Dehazing")
        if not ckpt_labels:
            st.warning("No trained checkpoints (.pth) found under outputs/checkpoints or outputs/experiments/runs.")
            return
        selected_ckpt = st.selectbox("Select Checkpoint", ckpt_labels)
        uploaded = st.file_uploader("Upload Hazy RGB Image", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            hazy_img = Image.open(uploaded).convert("RGB")
            with st.spinner("Running dehazing inference..."):
                res = run_single_image_dehaze(hazy_img, selected_ckpt, device_pref="auto")
            col1, col2 = st.columns(2)
            col1.image(hazy_img, caption="Original Hazy Image", use_container_width=True)
            col2.image(res["restored_image"], caption=f"Restored ({res['model_name']})", use_container_width=True)
            st.info(f"Model: **{res['model_name']}** | Inference time: **{res['inference_ms']:.2f} ms**")

            buf = io.BytesIO()
            res["restored_image"].save(buf, format="PNG")
            st.download_button("Download Restored PNG", data=buf.getvalue(), file_name="restored.png", mime="image/png")

    elif page == "2. Model Comparison":
        st.title("Side-by-Side Model Comparison")
        if not ckpt_labels:
            st.warning("No trained checkpoints (.pth) found.")
            return
        selected = st.multiselect("Select Checkpoints to Compare", ckpt_labels, default=ckpt_labels[:2])
        uploaded = st.file_uploader("Upload Hazy Image", type=["png", "jpg", "jpeg"])
        if uploaded is not None and selected:
            hazy_img = Image.open(uploaded).convert("RGB")
            cols = st.columns(len(selected) + 1)
            cols[0].image(hazy_img, caption="Original Hazy", use_container_width=True)
            for idx, ckpt in enumerate(selected, start=1):
                res = run_single_image_dehaze(hazy_img, ckpt, device_pref="auto")
                cols[idx].image(
                    res["restored_image"],
                    caption=f"{res['model_name']} ({res['inference_ms']:.1f} ms)",
                    use_container_width=True,
                )
            st.caption("Note: PSNR and SSIM are not displayed without a ground-truth reference image.")

    elif page == "3. Metrics":
        st.title("Full-Reference Image Quality Metrics")
        st.caption("Assumes RGB images normalized to [0, 1] with identical spatial dimensions.")
        c1, c2 = st.columns(2)
        pred_file = c1.file_uploader("Upload Restored / Hazy Image", type=["png", "jpg", "jpeg"], key="pred")
        gt_file = c2.file_uploader("Upload Ground-Truth Clear Image", type=["png", "jpg", "jpeg"], key="gt")
        if pred_file is not None and gt_file is not None:
            try:
                metrics = compute_pair_metrics_from_pil(Image.open(pred_file), Image.open(gt_file))
                st.json(metrics)
            except Exception as exc:
                st.error(f"Metric computation failed: {exc}")

    elif page == "4. Experiment Results":
        st.title("Experiment & Complexity Results")
        for title, path in (
            ("Model Complexity Comparison", "outputs/experiments/model_complexity_comparison.csv"),
            ("Architecture Comparison", "outputs/experiments/architecture_comparison.csv"),
            ("Ablation Comparison", "outputs/experiments/ablation_comparison.csv"),
            ("Training History", "outputs/logs/training_history.csv"),
        ):
            st.subheader(title)
            rows = load_csv_rows(path)
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.info(f"No data available yet at `{path}`.")

        for img_path in sorted(Path("outputs/experiments/graphs").glob("*.png")):
            st.image(str(img_path), caption=img_path.name)

    elif page == "5. About the Project":
        st.title("DeLTA — Deep Learning for Image Dehazing")
        st.markdown(
            """
            - **Model**: MCGA-Net (Multi-Cue Guided Global-Context U-Net)
            - **Haze Cues**: Luminance, saturation, local luminance variance, and dark channel.
            - **Training Dataset**: RESIDE-6K (`5,400` train / `600` val with seed `42`; `1,000` test reserved).
            - **External Evaluation**: Haze1k (`thin`, `moderate`, `thick`).
            - **Limitations**: Full 100-epoch GPU training has not been completed on this CPU-only environment.
            """
        )


if __name__ == "__main__":
    main()
