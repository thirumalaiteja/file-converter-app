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


def get_page_text_with_ocr(page, temp_dir):
    """Extracts selectable text from a PDF page, falling back to RapidOCR on scanned pages."""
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


def ocr_page_to_table(image_path):
    """Reconstructs rows and columns from OCR bounding boxes into a 2D grid."""
    blocks = _run_ocr_blocks(image_path)
    if not blocks:
        return []
    return _blocks_to_grid(blocks)


def _normalize_excel_cell(val):
    """Cleans encoding glitches and converts numeric strings into Excel numbers when safe."""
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

    # Convert plain numbers or comma-formatted numbers (e.g., "1,250.50") to float/int
    numeric_candidate = text.replace(",", "")
    if numeric_candidate.lstrip("-").replace(".", "", 1).isdigit():
        try:
            num = float(numeric_candidate)
            return int(num) if num.is_integer() else num
        except ValueError:
            pass

    return text


def pdf_to_xlsx(pdf_path, xlsx_path, temp_dir):
    """
    Converts a PDF into an Excel (.xlsx) workbook using:
      1. pdfplumber table extraction for structured vector tables
      2. vector_page_to_table for aligned vector text
      3. RapidOCR layout reconstruction for scanned/image PDFs
    """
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

        # 1. Vector table extraction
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

        # 2. Vector text layout reconstruction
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

        # 3. OCR layout reconstruction for scanned/image pages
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
