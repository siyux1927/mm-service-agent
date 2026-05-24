import re
import json
from pathlib import Path

MANUAL_DIR = Path("手册")


def parse_manual(txt_path: Path) -> tuple[str, list[str]]:
    """解析手册 TXT，返回 (text_with_PIC_markers, ordered_image_ids)"""
    content = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    try:
        data = json.loads(content)
        text = data[0]
        image_ids = data[1] if len(data) > 1 else []
    except (json.JSONDecodeError, IndexError):
        # 降级：按原文处理，无图片
        text = content
        image_ids = []
    return text, image_ids


def chunk_with_images(
    text: str, image_ids: list[str], source: str, chunk_size: int = 500
) -> list[dict]:
    """
    将带 <PIC> 标记的文本分块，每块保留其对应的图片 ID 子集。

    策略：先给每个 <PIC> 编号为 <PIC_N>，按段落聚合到 chunk_size，
    再将块内的 <PIC_N> 还原为 <PIC> 并映射到对应 image_ids[N]。
    """
    # 1. 给每个 <PIC> 编号
    pic_counter = [0]

    def replace_pic(m):
        idx = pic_counter[0]
        pic_counter[0] += 1
        return f"<PIC_{idx}>"

    indexed_text = re.sub(r"<PIC>", replace_pic, text)

    # 2. 按段落分割（手册使用单换行和 # 标题分节）
    # 按换行符分割，并过滤空行
    raw_parts = re.split(r"\n", indexed_text)
    paragraphs = []
    for part in raw_parts:
        part = part.strip()
        if part:
            paragraphs.append(part)

    chunks = []
    current_text = ""
    current_pic_indices: list[int] = []

    def flush_chunk():
        if current_text.strip():
            restored = re.sub(r"<PIC_\d+>", "<PIC>", current_text.strip())
            valid_ids = [
                image_ids[i] for i in current_pic_indices if i < len(image_ids)
            ]
            chunks.append({"text": restored, "images": valid_ids, "source": source})

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        pic_indices_in_para = [
            int(m.group(1)) for m in re.finditer(r"<PIC_(\d+)>", para)
        ]

        if len(current_text) + len(para) > chunk_size and current_text:
            flush_chunk()
            current_text = para
            current_pic_indices = pic_indices_in_para
        else:
            current_text = current_text + "\n" + para if current_text else para
            current_pic_indices.extend(pic_indices_in_para)

    flush_chunk()
    return chunks


def load_all_chunks() -> list[dict]:
    """加载所有手册，返回分块列表"""
    all_chunks = []
    for txt_file in sorted(MANUAL_DIR.glob("*.txt")):
        print(f"  解析: {txt_file.name}")
        text, image_ids = parse_manual(txt_file)
        chunks = chunk_with_images(text, image_ids, source=txt_file.stem)
        all_chunks.extend(chunks)
        print(f"    → {len(chunks)} 块，{len(image_ids)} 张图片")
    return all_chunks
