import pytest

from student_handbook_rag.config import RAW_PDF_PATH
from student_handbook_rag.ingestion_models import IngestionValidationError
from student_handbook_rag.loader import (
    INGESTION_VERSION,
    classify_revision_pair,
    clean_page_text,
    compute_content_hash,
    detect_block_type,
    detect_section_heading,
    extract_printed_page_label,
    ragchunking,
    ragload,
    validate_source_file,
)


def test_load_utf8_text(tmp_path):
    source = tmp_path / "fixture.txt"
    content = "Synthetic test fixture: sinh viên sử dụng thư viện.\n" * 30
    source.write_text(content, encoding="utf-8")
    docs = ragload(str(source))
    assert len(docs) == 1
    assert docs[0].page_content == content
    assert docs[0].metadata["document"] == "fixture.txt"


def test_chunk_text_preserves_metadata(tmp_path):
    source = tmp_path / "fixture.txt"
    source.write_text(
        "Synthetic test fixture: sinh viên sử dụng thư viện.\n" * 30, encoding="utf-8"
    )
    docs = ragload(str(source))
    chunks = ragchunking(docs, chunk_size=100, chunk_overlap=20, deduplicate=False)
    assert len(chunks) > 1
    assert all(chunk.metadata["document"] == "fixture.txt" for chunk in chunks)
    assert "chunk_id" in chunks[0].metadata


def test_clean_page_text():
    """Verify removal of STSV header/footer artifacts and space normalization."""
    dirty = "   8 * STSV \n\nNội dung chính của trang.  \nSTSV * 29\n\n\n\nKết luận."
    cleaned = clean_page_text(dirty)
    assert "STSV" not in cleaned
    assert "Nội dung chính của trang." in cleaned
    assert "Kết luận." in cleaned
    assert "\n\n\n" not in cleaned


def test_detect_section_heading():
    """Verify section heading detection regex."""
    assert (
        detect_section_heading("PHẦN 2.1. QUY CHẾ ĐÀO TẠO ĐẠI HỌC")
        == "PHẦN 2.1. QUY CHẾ ĐÀO TẠO ĐẠI HỌC"
    )
    assert (
        detect_section_heading("Điều 9. Đánh giá và tính điểm học phần")
        == "Điều 9. Đánh giá và tính điểm học phần"
    )
    assert (
        detect_section_heading("VIII. THƯ VIỆN TRƯỜNG ĐH GTVT") == "VIII. THƯ VIỆN TRƯỜNG ĐH GTVT"
    )
    assert detect_section_heading("1. GIỚI THIỆU CHUNG") == "1. GIỚI THIỆU CHUNG"
    assert detect_section_heading("Chỉ là một dòng văn bản bình thường.") is None


def test_load_official_pdf():
    """Verify official sotaysvk67.pdf loads pages with full metadata."""
    docs = ragload(RAW_PDF_PATH)
    assert len(docs) > 80  # 93 non-empty pages out of 97
    pages = [d.metadata["page"] for d in docs]
    assert 10 in pages
    doc_10 = next(d for d in docs if d.metadata["page"] == 10)
    assert doc_10.metadata["document"] == "sotaysvk67.pdf"
    assert doc_10.metadata["page"] == 10
    assert doc_10.metadata["book_page"] == 8
    assert "section" in doc_10.metadata
    assert len(doc_10.page_content) > 0


def test_chunk_official_pdf():
    """Verify chunks have unique chunk_ids and preserve page metadata."""
    docs = ragload(RAW_PDF_PATH)[:5]
    chunks = ragchunking(docs, chunk_size=600, chunk_overlap=100)
    assert len(chunks) >= 5
    for idx, c in enumerate(chunks):
        assert "chunk_id" in c.metadata
        assert "page" in c.metadata
        assert "book_page" in c.metadata
        assert "section" in c.metadata
        assert c.metadata["chunk_index"] == idx
        assert c.metadata["ingestion_version"] == INGESTION_VERSION
        assert "content_hash" in c.metadata
        assert "source_sha256" in c.metadata


def test_lowercase_clause_not_treated_as_heading():
    """Ensure numbered clauses like '3. Nội dung...' do not overwrite Điều/Chương headings."""
    assert detect_section_heading("3. Nội dung, chuẩn đầu ra của chương trình đào tạo") is None
    assert detect_section_heading("7. Hiệu trưởng giao nhiệm vụ xây dựng") is None


def test_txt_multipage_and_hierarchy_tracking(tmp_path):
    """Verify .txt form-feed pagination and multi-level hierarchy tracking across chunks."""
    source = tmp_path / "regulation.txt"
    page1 = (
        "PHẦN 2.1. QUY CHẾ ĐÀO TẠO ĐẠI HỌC\n"
        "Chương I\n"
        "NHỮNG QUY ĐỊNH CHUNG\n"
        "Điều 1. Phạm vi điều chỉnh\n"
        "1. Quy chế này áp dụng cho sinh viên hệ chính quy.\n" + ("Nội dung điều 1. " * 20)
    )
    page2 = (
        "3. Nội dung bổ sung của điều một. "
        + ("Chi tiết áp dụng cho sinh viên chính quy. " * 6)
        + "\nĐiều 2. Đối tượng áp dụng\n"
        "Sinh viên đại học chính quy phải tuân thủ quy định này.\n"
    )
    source.write_text(f"{page1}\x0c{page2}", encoding="utf-8")

    docs = ragload(str(source))
    assert len(docs) == 2
    assert docs[0].metadata["source_type"] == "txt"
    assert docs[0].metadata["part"] == "PHẦN 2.1. QUY CHẾ ĐÀO TẠO ĐẠI HỌC"
    assert docs[0].metadata["chapter"] == "Chương I: NHỮNG QUY ĐỊNH CHUNG"
    assert docs[0].metadata["article"] == "Điều 1. Phạm vi điều chỉnh"

    chunks = ragchunking(docs, chunk_size=220, chunk_overlap=30)
    assert any(c.metadata["article"] == "Điều 2. Đối tượng áp dụng" for c in chunks)
    # Clause '3. Nội dung...' on page 2 must still inherit Điều 1 until Điều 2 starts.
    page2_first = next(c for c in chunks if c.metadata["page"] == 2)
    assert page2_first.metadata["article"] == "Điều 1. Phạm vi điều chỉnh"
    assert "PHẦN 2.1" in page2_first.metadata["section_path"]


def test_chunk_deduplication_and_contiguous_index(tmp_path):
    """Verify normalized-duplicate chunks are removed while chunk_index stays contiguous."""
    source = tmp_path / "dup.txt"
    dup_block = "Điều 5. Điều kiện xét học bổng khuyến khích học tập."
    source.write_text(f"{dup_block}\x0c  {dup_block}  ", encoding="utf-8")

    docs = ragload(str(source))
    assert len(docs) == 2
    raw_chunks = ragchunking(docs, chunk_size=500, chunk_overlap=0, deduplicate=False)
    dedup_chunks = ragchunking(docs, chunk_size=500, chunk_overlap=0, deduplicate=True)

    assert len(raw_chunks) == 2
    assert len(dedup_chunks) == 1
    assert dedup_chunks[0].metadata["chunk_index"] == 0
    assert dedup_chunks[0].metadata["content_hash"] == compute_content_hash(dup_block)


def test_source_validation_rejects_bad_inputs(tmp_path):
    """Verify signature, empty-file, binary-disguised TXT, and UTF-8 validation."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    with pytest.raises(IngestionValidationError, match="empty"):
        validate_source_file(str(empty_txt))

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(IngestionValidationError, match="signature"):
        validate_source_file(str(fake_pdf))

    binary_txt = tmp_path / "disguised.txt"
    binary_txt.write_bytes(b"%PDF-1.4\n\x00binary")
    with pytest.raises(IngestionValidationError, match="Binary"):
        validate_source_file(str(binary_txt))

    bad_utf8 = tmp_path / "latin1.txt"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(IngestionValidationError, match="UTF-8"):
        validate_source_file(str(bad_utf8))


def test_printed_page_label_and_block_type():
    """Verify printed page label extraction and block type classification."""
    assert extract_printed_page_label("8 * STSV\nNội dung") == "8"
    assert extract_printed_page_label("STSV * 29\nNội dung") == "29"
    assert extract_printed_page_label("Không có số trang") == ""

    assert detect_block_type("Điều 5. Học bổng khuyến khích") == "heading"
    assert detect_block_type("- Mục 1\n- Mục 2\n- Mục 3") == "list"
    assert detect_block_type("Cột A | Cột B\n1 | 2") == "table_like"
    assert detect_block_type("Đây là một đoạn văn bản thông thường.") == "paragraph"


def test_classify_revision_pair_preserves_distinct_revisions(tmp_path):
    """Verify exact, normalized, and distinct revision classification."""
    f1 = tmp_path / "v1.txt"
    f2 = tmp_path / "v2.txt"
    f3 = tmp_path / "v3.txt"
    f1.write_text("Điều 1. Quy định K67.", encoding="utf-8")
    f2.write_text("  Điều 1.   Quy định K67.  ", encoding="utf-8")
    f3.write_text("Điều 1. Quy định K68.", encoding="utf-8")

    d1, d2, d3 = ragload(str(f1)), ragload(str(f2)), ragload(str(f3))
    assert classify_revision_pair(d1, d1).classification == "exact_duplicate"
    assert classify_revision_pair(d1, d2).classification == "normalized_duplicate"
    assert classify_revision_pair(d1, d3).classification == "distinct_revision"
