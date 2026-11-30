import os
import html
import math
import uuid
import shutil
import zipfile
import tarfile
import subprocess
from collections import defaultdict

import pandas as pd
from PIL import Image

# Mappings of supported target formats for each source format
SUPPORTED_MAPPINGS = {
    # Images
    'png': ['jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tiff', 'ico', 'pdf'],
    'jpg': ['png', 'jpeg', 'webp', 'bmp', 'gif', 'tiff', 'ico', 'pdf'],
    'jpeg': ['png', 'jpg', 'webp', 'bmp', 'gif', 'tiff', 'ico', 'pdf'],
    'webp': ['png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff', 'ico', 'pdf'],
    'bmp': ['png', 'jpg', 'jpeg', 'webp', 'gif', 'tiff', 'ico', 'pdf'],
    'gif': ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tiff', 'ico', 'pdf'],
    'tiff': ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'ico', 'pdf'],
    'ico': ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tiff', 'pdf'],

    # Documents
    'pdf': ['docx', 'txt', 'png', 'jpg', 'webp', 'xlsx'],
    'docx': ['pdf', 'txt'],
    'txt': ['pdf', 'docx'],

    # Spreadsheets / Data
    'xlsx': ['csv', 'json', 'html'],
    'csv': ['xlsx', 'json', 'html'],
    'json': ['csv', 'xlsx'],

    # Archives
    'zip': ['tar.gz', 'tar'],
    'tar': ['zip', 'tar.gz'],
    'tar.gz': ['zip', 'tar'],
}

_RAPID_OCR = None


def get_ocr_engine():
    """Lazily initializes and caches RapidOCR (ONNX Runtime) for fast, low-memory OCR."""
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def _run_ocr_blocks(image_path, min_score=0.45):
    """Runs RapidOCR on an image and returns layout blocks with bounding boxes."""
    engine = get_ocr_engine()
    ocr_result, _ = engine(image_path)
    if not ocr_result:
        return []

    blocks = []
    for box, text, score in ocr_result:
        if score is not None and float(score) < min_score:
            continue
        clean_text = str(text).strip()
        if not clean_text:
            continue

        x_coords = [pt[0] for pt in box]
        y_coords = [pt[1] for pt in box]
        x_min, x_max = float(min(x_coords)), float(max(x_coords))
        y_min, y_max = float(min(y_coords)), float(max(y_coords))

        blocks.append({
            'text': clean_text,
            'xmin': x_min,
            'xmax': x_max,
            'ymin': y_min,
            'ymax': y_max,
            'height': max(y_max - y_min, 1.0),
        })
    return blocks


def convert_file(src_path, dest_path, src_ext, target_ext, temp_dir):
    """
    Routes conversion request to the appropriate sub-module.
    Returns: (success_bool, result_path_or_error_msg, is_multi_page_pdf_zip)
    """
    src_ext = src_ext.lower().lstrip('.')
    target_ext = target_ext.lower().lstrip('.')

    if src_ext not in SUPPORTED_MAPPINGS or target_ext not in SUPPORTED_MAPPINGS[src_ext]:
        return False, f"Conversion from .{src_ext} to .{target_ext} is not supported.", False

    try:
        # IMAGE CONVERSIONS
        if src_ext in ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tiff', 'ico']:
            if target_ext == 'pdf':
                return image_to_pdf(src_path, dest_path)
            return convert_image(src_path, dest_path, target_ext)

        # PDF CONVERSIONS
        elif src_ext == 'pdf':
            if target_ext == 'docx':
                return pdf_to_docx(src_path, dest_path, temp_dir)
            elif target_ext == 'txt':
                return pdf_to_txt(src_path, dest_path, temp_dir)
            elif target_ext == 'xlsx':
                return pdf_to_xlsx(src_path, dest_path, temp_dir)
            elif target_ext in ['png', 'jpg', 'jpeg', 'webp']:
                res_path, is_zip = pdf_to_images(src_path, dest_path, target_ext, temp_dir)
                return True, res_path, is_zip

        # DOCX CONVERSIONS
        elif src_ext == 'docx':
            if target_ext == 'pdf':
                return docx_to_pdf(src_path, dest_path, temp_dir)
            elif target_ext == 'txt':
                return docx_to_txt(src_path, dest_path)

        # TXT CONVERSIONS
        elif src_ext == 'txt':
            if target_ext == 'pdf':
                return txt_to_pdf(src_path, dest_path)
            elif target_ext == 'docx':
                return txt_to_docx(src_path, dest_path)

        # DATA CONVERSIONS
        elif src_ext in ['csv', 'xlsx', 'json']:
            return convert_data(src_path, dest_path, src_ext, target_ext)

        # ARCHIVE CONVERSIONS
        elif src_ext in ['zip', 'tar', 'tar.gz']:
            return convert_archive(src_path, dest_path, src_ext, target_ext, temp_dir)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return False, str(e), False

    return False, "Unknown converter error", False


# ----------------- Image Helpers -----------------

def _flatten_alpha_to_rgb(img):
    if img.mode in ('RGBA', 'LA', 'P'):
        background = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert('RGBA')
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return img.convert('RGB')


def convert_image(src_path, dest_path, target_ext):
    img = Image.open(src_path)
    if target_ext in ['jpg', 'jpeg']:
        img = _flatten_alpha_to_rgb(img)

    save_format = target_ext.upper()
    if save_format == 'JPG':
        save_format = 'JPEG'

    img.save(dest_path, format=save_format)
    return True, dest_path, False


def image_to_pdf(src_path, dest_path):
    img = Image.open(src_path)
    img = _flatten_alpha_to_rgb(img)
    img.save(dest_path, "PDF", resolution=100.0)
    return True, dest_path, False


# ----------------- PDF Helpers -----------------

def get_page_text_with_ocr(page, temp_dir):
    vector_text = page.get_text()
    if len(vector_text.strip()) > 50:
        return vector_text

    pix = page.get_pixmap(dpi=220)
    temp_img_path = os.path.join(temp_dir, f"ocr_txt_{uuid.uuid4().hex}.png")
    pix.save(temp_img_path)

    try:
        blocks = _run_ocr_blocks(temp_img_path)
        return "\n".join(b['text'] for b in blocks)
    except Exception as e:
        print(f"OCR failed on page {page.number + 1}: {e}")
        return vector_text
    finally:
        if os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except OSError:
                pass


def pdf_to_docx(pdf_path, docx_path, temp_dir):
    import fitz
    doc = fitz.open(pdf_path)
    total_chars = sum(len(page.get_text().strip()) for page in doc)
    num_pages = len(doc)
    doc.close()

    if num_pages > 0 and (total_chars / num_pages) > 50:
        from pdf2docx import Converter
        cv = Converter(pdf_path)
        cv.convert(docx_path, start=0, end=None)
        cv.close()
        return True, docx_path, False

    import docx
    doc_out = docx.Document()
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = get_page_text_with_ocr(page, temp_dir)
        if page_num > 0:
            doc_out.add_page_break()
        for line in text.split('\n'):
            if line.strip():
                doc_out.add_paragraph(line.strip())
    doc.close()
    doc_out.save(docx_path)
    return True, docx_path, False


def pdf_to_txt(pdf_path, txt_path, temp_dir):
    import fitz
    doc = fitz.open(pdf_path)
    chunks = [get_page_text_with_ocr(page, temp_dir) for page in doc]
    doc.close()
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks))
    return True, txt_path, False


def pdf_to_images(pdf_path, dest_path, target_ext, temp_dir):
    import fitz
    doc = fitz.open(pdf_path)
    num_pages = len(doc)

    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    out_folder = os.path.join(temp_dir, f"pdf_pages_{uuid.uuid4().hex}")
    os.makedirs(out_folder, exist_ok=True)

    generated_files = []
    for i in range(num_pages):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=150)
        img_path = os.path.join(out_folder, f"{base_name}_page_{i + 1}.{target_ext}")
        pix.save(img_path)
        generated_files.append(img_path)
    doc.close()

    if num_pages == 1:
        shutil.copy(generated_files[0], dest_path)
        shutil.rmtree(out_folder, ignore_errors=True)
        return dest_path, False

    zip_dest = dest_path if dest_path.endswith('.zip') else os.path.splitext(dest_path)[0] + f".{target_ext}.zip"
    with zipfile.ZipFile(zip_dest, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for f in generated_files:
            zipf.write(f, os.path.basename(f))

    shutil.rmtree(out_folder, ignore_errors=True)
    return zip_dest, True


# ----------------- Document Helpers -----------------

def docx_to_pdf(docx_path, pdf_path, temp_dir):
    try:
        from docx2pdf import convert
        convert(docx_path, pdf_path)
        if os.path.exists(pdf_path):
            return True, pdf_path, False
    except Exception as e:
        print(f"docx2pdf unavailable: {e}")

    libreoffice_bin = shutil.which("libreoffice") or shutil.which("soffice")
    if libreoffice_bin:
        try:
            subprocess.run(
                [libreoffice_bin, "--headless", "--convert-to", "pdf", "--outdir", temp_dir, docx_path],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            generated_pdf = os.path.join(
                temp_dir, os.path.splitext(os.path.basename(docx_path))[0] + ".pdf"
            )
            if os.path.exists(generated_pdf):
                shutil.move(generated_pdf, pdf_path)
                return True, pdf_path, False
        except Exception as e:
            print(f"LibreOffice conversion failed: {e}")

    import docx
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

    doc = docx.Document(docx_path)
    pdf_doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        'DocxBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            story.append(Paragraph(html.escape(text), body_style))
        else:
            story.append(Spacer(1, 10))

    pdf_doc.build(story)
    return True, pdf_path, False


def docx_to_txt(docx_path, txt_path):
    import docx
    doc = docx.Document(docx_path)
    text = "\n".join([p.text for p in doc.paragraphs])
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    return True, txt_path, False


def txt_to_pdf(txt_path, pdf_path):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

    pdf_doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        'TxtBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = []
    with open(txt_path, 'r', encoding="utf-8", errors='ignore') as f:
        content = f.read()

    for p in content.split('\n'):
        p_clean = p.strip()
        if p_clean:
            story.append(Paragraph(html.escape(p_clean), body_style))
        else:
            story.append(Spacer(1, 10))

    pdf_doc.build(story)
    return True, pdf_path, False


def txt_to_docx(txt_path, docx_path):
    import docx
    doc = docx.Document()
    with open(txt_path, "r", encoding="utf-8", errors='ignore') as f:
        content = f.read()
    for line in content.split('\n'):
        doc.add_paragraph(line)
    doc.save(docx_path)
    return True, docx_path, False


# ----------------- Data/Spreadsheet Helpers -----------------

def convert_data(src_path, dest_path, src_ext, target_ext):
    if src_ext == 'csv':
        df = pd.read_csv(src_path)
    elif src_ext == 'xlsx':
        df = pd.read_excel(src_path)
    elif src_ext == 'json':
        df = pd.read_json(src_path)
    else:
        raise ValueError(f"Unsupported data source extension: .{src_ext}")

    if target_ext == 'csv':
        df.to_csv(dest_path, index=False)
    elif target_ext == 'xlsx':
        df.to_excel(dest_path, index=False)
    elif target_ext == 'json':
        df.to_json(dest_path, orient='records', indent=4)
    elif target_ext == 'html':
        df.to_html(dest_path, index=False, classes='table table-striped table-hover')
    else:
        raise ValueError(f"Unsupported data target extension: .{target_ext}")

    return True, dest_path, False


# ----------------- Archive Helpers -----------------

def _safe_extract_tar(tarf, extract_dir):
    base = os.path.abspath(extract_dir)
    for member in tarf.getmembers():
        target = os.path.abspath(os.path.join(base, member.name))
        if not target.startswith(base + os.sep) and target != base:
            raise ValueError(f"Unsafe path in archive: {member.name}")
    tarf.extractall(extract_dir)


def convert_archive(src_path, dest_path, src_ext, target_ext, temp_dir):
    extract_dir = os.path.join(temp_dir, f"extract_{uuid.uuid4().hex}")
    os.makedirs(extract_dir, exist_ok=True)

    if src_ext == 'zip':
        with zipfile.ZipFile(src_path, 'r') as zipf:
            zipf.extractall(extract_dir)
    elif src_ext in ['tar', 'tar.gz']:
        mode = 'r:gz' if src_ext == 'tar.gz' else 'r:'
        with tarfile.open(src_path, mode) as tarf:
            _safe_extract_tar(tarf, extract_dir)

    if target_ext == 'zip':
        with zipfile.ZipFile(dest_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(extract_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, extract_dir)
                    zipf.write(full_path, rel_path)
    elif target_ext in ['tar', 'tar.gz']:
        mode = 'w:gz' if target_ext == 'tar.gz' else 'w'
        with tarfile.open(dest_path, mode) as tarf:
            for root, _, files in os.walk(extract_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, extract_dir)
                    tarf.add(full_path, rel_path)

    shutil.rmtree(extract_dir, ignore_errors=True)
    return True, dest_path, False


# ----------------- Advanced PDF to Excel Helpers -----------------

def cluster_columns(blocks):
    if not blocks:
        return [], []

    blocks_sorted = sorted(blocks, key=lambda b: b['xmin'])
    widths = [b['xmax'] - b['xmin'] for b in blocks_sorted]
    avg_width = sum(widths) / len(widths) if widths else 0

    normal_blocks = [b for b in blocks_sorted if (b['xmax'] - b['xmin']) < avg_width * 2.2]
    if not normal_blocks:
        normal_blocks = blocks_sorted

    lanes = []
    for b in sorted(normal_blocks, key=lambda x: x['xmin']):
        xmin, xmax = b['xmin'], b['xmax']
        matched_lane_idx = -1
        max_overlap = 0.0

        for idx, (lmin, lmax) in enumerate(lanes):
            overlap = min(xmax, lmax) - max(xmin, lmin)
            if overlap > 0:
                overlap_ratio = overlap / min(lmax - lmin, xmax - xmin)
                if overlap_ratio > max_overlap:
                    max_overlap = overlap_ratio
                    matched_lane_idx = idx

        if matched_lane_idx != -1 and max_overlap > 0.3:
            lmin, lmax = lanes[matched_lane_idx]
            lanes[matched_lane_idx] = (min(lmin, xmin), max(lmax, xmax))
        else:
            lanes.append((xmin, xmax))

    lanes.sort(key=lambda l: (l[0] + l[1]) / 2.0)

    merged_lanes = []
    for lane in lanes:
        if not merged_lanes:
            merged_lanes.append(lane)
        else:
            last_l = merged_lanes[-1]
            gap = lane[0] - last_l[1]
            overlap = min(lane[1], last_l[1]) - max(lane[0], last_l[0])
            if overlap > 0 or gap < 15:
                merged_lanes[-1] = (min(last_l[0], lane[0]), max(last_l[1], lane[1]))
            else:
                merged_lanes.append(lane)

    col_starts = sorted(l[0] for l in merged_lanes)
    return col_starts, merged_lanes


def _blocks_to_grid(blocks):
    blocks.sort(key=lambda b: b['ymin'])
    rows = []
    for block in blocks:
        placed = False
        for row in rows:
            row_ymin = min(b['ymin'] for b in row)
            row_ymax = max(b['ymax'] for b in row)
            row_height = row_ymax - row_ymin
            overlap = min(block['ymax'], row_ymax) - max(block['ymin'], row_ymin)
            if overlap > 0:
                min_h = min(block['height'], row_height)
                if min_h > 0 and (overlap / min_h) > 0.4:
                    row.append(block)
                    placed = True
                    break
        if not placed:
            rows.append([block])

    rows.sort(key=lambda r: min(b['ymin'] for b in r))
    for row in rows:
        row.sort(key=lambda b: b['xmin'])

    col_starts, lanes = cluster_columns(blocks)
    if not col_starts:
        return []

    table_data = []
    for row in rows:
        row_data = [""] * len(col_starts)
        for block in row:
            xmin, xmax = block['xmin'], block['xmax']
            best_col_idx = -1
            max_overlap = -1.0
            for idx, (lmin, lmax) in enumerate(lanes):
                overlap = min(xmax, lmax) - max(xmin, lmin)
                if overlap > 0 and (xmax - xmin) > 0:
                    overlap_ratio = overlap / (xmax - xmin)
                    if overlap_ratio > max_overlap:
                        max_overlap = overlap_ratio
                        best_col_idx = idx

            if best_col_idx == -1 or max_overlap < 0.1:
                best_col_idx = min(range(len(col_starts)), key=lambda i: abs(block['xmin'] - col_starts[i]))

            if row_data[best_col_idx]:
                row_data[best_col_idx] += " " + block['text']
            else:
                row_data[best_col_idx] = block['text']
        table_data.append(row_data)

    return table_data


def vector_page_to_table(page):
    words = page.get_text("words")
    if not words:
        return []

    line_groups = defaultdict(list)
    for x0, y0, x1, y1, word, block_no, line_no, _ in words:
        line_groups[(block_no, line_no)].append((x0, y0, x1, y1, word))

    blocks = []
    for (_, _), grp_words in line_groups.items():
        grp_words.sort(key=lambda w: w[0])
        x0 = min(w[0] for w in grp_words)
        y0 = min(w[1] for w in grp_words)
        x1 = max(w[2] for w in grp_words)
        y1 = max(w[3] for w in grp_words)
        blocks.append({
            'text': " ".join(w[4] for w in grp_words).strip(),
            'xmin': x0,
            'xmax': x1,
            'ymin': y0,
            'ymax': y1,
            'height': max(y1 - y0, 1.0),
        })

    return _blocks_to_grid(blocks)


def ocr_page_to_table(image_path):
    blocks = _run_ocr_blocks(image_path)
    if not blocks:
        return []
    return _blocks_to_grid(blocks)


def _normalize_excel_cell(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if math.isnan(val) else val

    text = str(val).strip()
    if not text or text.lower() == "nan":
        return None

    text = (
        text.replace('\ufffdC', '°C')
        .replace('\ufffdF', '°F')
        .replace('\ufffd ', '• ')
        .replace('\ufffd', '• ')
    )

    numeric_candidate = text.replace(",", "")
    if numeric_candidate.lstrip("-").replace(".", "", 1).isdigit():
        try:
            num = float(numeric_candidate)
            return int(num) if num.is_integer() else num
        except ValueError:
            pass

    return text


def pdf_to_xlsx(pdf_path, xlsx_path, temp_dir):
    import pdfplumber
    import fitz
    from openpyxl.styles import Border, Side, Font, Alignment
    from openpyxl.utils import get_column_letter

    all_dfs = []
    doc = fitz.open(pdf_path)

    try:
        pdf_plumber_doc = pdfplumber.open(pdf_path)
    except Exception as e:
        print(f"pdfplumber could not open PDF: {e}")
        pdf_plumber_doc = None

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        page_tables = []

        if pdf_plumber_doc and page_num < len(pdf_plumber_doc.pages):
            try:
                tables = pdf_plumber_doc.pages[page_num].extract_tables() or []
                for table in tables:
                    has_content = any(
                        any(cell is not None and str(cell).strip() != "" for cell in row)
                        for row in table
                    )
                    if has_content:
                        page_tables.append(pd.DataFrame(table))
            except Exception as e:
                print(f"pdfplumber table extraction error on page {page_num + 1}: {e}")

        if page_tables:
            all_dfs.extend(page_tables)
            continue

        try:
            words = page.get_text("words")
            text_len = len(page.get_text().strip())
            if words and text_len > 50:
                table_data = vector_page_to_table(page)
                if table_data:
                    all_dfs.append(pd.DataFrame(table_data))
                    continue
        except Exception as vec_err:
            print(f"Vector text grouping error on page {page_num + 1}: {vec_err}")

        pix = page.get_pixmap(dpi=250)
        temp_img_path = os.path.join(temp_dir, f"ocr_page_{uuid.uuid4().hex}.png")
        pix.save(temp_img_path)
        try:
            table_data = ocr_page_to_table(temp_img_path)
            if table_data:
                all_dfs.append(pd.DataFrame(table_data))
        except Exception as ocr_err:
            print(f"OCR table error on page {page_num + 1}: {ocr_err}")
        finally:
            if os.path.exists(temp_img_path):
                try:
                    os.remove(temp_img_path)
                except OSError:
                    pass

    doc.close()
    if pdf_plumber_doc:
        pdf_plumber_doc.close()

    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        if all_dfs:
            cleaned_dfs = []
            for df in all_dfs:
                cleaned = df.copy()
                for col in cleaned.columns:
                    cleaned[col] = cleaned[col].apply(_normalize_excel_cell)
                cleaned = cleaned.dropna(how="all")
                if not cleaned.empty:
                    cleaned_dfs.append(cleaned)

            start_row = 0
            for df in cleaned_dfs:
                df.to_excel(
                    writer,
                    sheet_name="Converted_Data",
                    startrow=start_row,
                    index=False,
                    header=False,
                )
                start_row += len(df) + 2

            worksheet = writer.sheets["Converted_Data"]
            thin_side = Side(style='thin', color='FFD0D7DE')
            cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

            start_row = 0
            for df in cleaned_dfs:
                num_cols = df.shape[1]
                for r_offset in range(len(df)):
                    row_idx = start_row + r_offset + 1
                    for c in range(1, num_cols + 1):
                        cell = worksheet.cell(row=row_idx, column=c)
                        if cell.value is not None:
                            cell.border = cell_border
                            if isinstance(cell.value, (int, float)):
                                cell.alignment = Alignment(horizontal="right", vertical="center")
                            else:
                                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                            if r_offset == 0:
                                cell.font = Font(bold=True)
                start_row += len(df) + 2

            for col in worksheet.columns:
                col_letter = get_column_letter(col[0].column)
                max_len = 0
                for cell in col:
                    val_str = str(cell.value or "")
                    first_line = val_str.split("\n")[0]
                    max_len = max(max_len, len(first_line))
                worksheet.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 48)
        else:
            pd.DataFrame([["Converter", "No readable text or tables found in the PDF."]]).to_excel(
                writer, sheet_name="Conversion_Summary", index=False, header=False
            )

    return True, xlsx_path, False
