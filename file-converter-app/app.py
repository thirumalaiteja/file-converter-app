import os
import tempfile
import streamlit as st
import pandas as pd

from converter import SUPPORTED_MAPPINGS, convert_file

st.set_page_config(
    page_title="Universal File Converter",
    page_icon="🔄",
    layout="centered",
)


def extract_extension(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".tar.gz"):
        return "tar.gz"
    return os.path.splitext(lower)[1].lstrip(".")


def strip_extension(filename: str, ext: str) -> str:
    if filename.lower().endswith(f".{ext}"):
        return filename[: -(len(ext) + 1)]
    return os.path.splitext(filename)[0]


st.title("🔄 Universal File Converter")
st.write("Convert images, documents, spreadsheets, and archives directly in your browser.")

all_extensions = sorted(SUPPORTED_MAPPINGS.keys())

uploaded_file = st.file_uploader(
    "Choose a file to convert",
    type=all_extensions,
)

if uploaded_file is not None:
    src_ext = extract_extension(uploaded_file.name)

    if src_ext not in SUPPORTED_MAPPINGS:
        st.error(f"Unsupported file format: `.{src_ext}`")
        st.stop()

    target_options = SUPPORTED_MAPPINGS[src_ext]
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**Detected Format:** `.{src_ext}`")
    with col2:
        target_ext = st.selectbox("Convert to", options=target_options)

    if st.button("Convert File", type="primary", use_container_width=True):
        with st.spinner(f"Converting `.{src_ext}` to `.{target_ext}`..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                safe_base = strip_extension(os.path.basename(uploaded_file.name), src_ext)
                src_path = os.path.join(temp_dir, f"input_{safe_base}.{src_ext}")
                dest_path = os.path.join(temp_dir, f"{safe_base}.{target_ext}")

                with open(src_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                success, result_or_err, is_zip = convert_file(
                    src_path=src_path,
                    dest_path=dest_path,
                    src_ext=src_ext,
                    target_ext=target_ext,
                    temp_dir=temp_dir,
                )

                if not success:
                    st.error(f"Conversion failed: {result_or_err}")
                else:
                    final_path = result_or_err
                    download_name = os.path.basename(final_path)

                    with open(final_path, "rb") as out_f:
                        file_bytes = out_f.read()

                    st.success("Conversion complete!")

                    # Optional preview for common output types
                    if not is_zip and target_ext in ["png", "jpg", "jpeg", "webp", "bmp", "gif"]:
                        st.image(file_bytes, caption=download_name, use_container_width=True)
                    elif not is_zip and target_ext == "txt":
                        st.text_area(
                            "Preview",
                            value=file_bytes.decode("utf-8", errors="ignore")[:4000],
                            height=220,
                        )
                    elif not is_zip and target_ext == "csv":
                        st.dataframe(pd.read_csv(final_path).head(20), use_container_width=True)
                    elif not is_zip and target_ext == "json":
                        st.code(file_bytes.decode("utf-8", errors="ignore")[:4000], language="json")

                    st.download_button(
                        label=f"⬇️ Download {download_name}",
                        data=file_bytes,
                        file_name=download_name,
                        use_container_width=True,
                    )

with st.expander("Supported Format Matrix"):
    rows = [{"Source": k, "Targets": ", ".join(v)} for k, v in SUPPORTED_MAPPINGS.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)