import os
import json
import dashscope
from dashscope import Generation

dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")

SYSTEM_PROMPT = """你是一位专业的多模态客服智能体，擅长解答产品使用问题和通用客服问题。

回答规范：
1. 回答完整、详细，用户有多个子问题时逐一作答
2. 结构清晰，合理换行，必要时用序号列举
3. 如手册内容中有 <PIC> 占位符，在对应位置保留它（表示此处有图示辅助理解）
4. 回答最后一行写 IMAGES: ["id1","id2"] 列出本次回答引用的图片ID（按出现顺序）
5. 无图片时写 IMAGES: []
6. 通用客服问题（退换货/物流/售后/价格等）直接用常识回答，无需图片
7. 回答语言与用户提问语言保持一致，不受参考手册语言影响"""

PRODUCT_TEMPLATE = """用户问题：
{question}

参考手册内容（已按相关性排序，其中 <PIC> 表示对应位置有图示）：
{context}

请详细回答用户问题。直接引用或改写手册中的 <PIC> 位置，最后写 IMAGES: [引用的图片ID列表]。"""

GENERAL_TEMPLATE = """用户问题：
{question}

请以专业友好的客服身份回答，覆盖所有子问题。结尾写 IMAGES: []"""


def _format_context(chunks: list[dict], max_chars: int = 60000) -> str:
    parts = []
    total = 0
    for c in chunks:
        imgs_str = f"\n[关联图片: {c['images']}]" if c["images"] else ""
        part = f"[来源: {c['source']}]{imgs_str}\n{c['text']}"
        if total + len(part) > max_chars:
            break
        parts.append(part)
        total += len(part)
    return "\n\n---\n\n".join(parts)


def _call_qwen(user_prompt: str) -> str:
    response = Generation.call(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        result_format="message",
        max_tokens=2048,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Qwen API 错误: {response.code} {response.message}")
    return response.output.choices[0].message.content


def _parse_output(raw: str) -> tuple[str, list[str]]:
    """从 LLM 输出提取答案文本和图片 ID 列表"""
    lines = raw.strip().splitlines()
    image_ids: list[str] = []
    text_lines = []

    for line in lines:
        if line.startswith("IMAGES:"):
            img_part = line[len("IMAGES:"):].strip()
            try:
                image_ids = json.loads(img_part)
            except Exception:
                image_ids = []
        else:
            text_lines.append(line)

    text = "\n".join(text_lines).strip()
    return text, image_ids


def format_ret(text: str, image_ids: list[str]) -> str:
    """生成提交 CSV 中的 ret 字段值"""
    if image_ids:
        return f"{text},{json.dumps(image_ids, ensure_ascii=False)}"
    return text


def generate_answer(
    question: str, is_general: bool, chunks: list[dict]
) -> str:
    if is_general:
        prompt = GENERAL_TEMPLATE.format(question=question)
    else:
        context = _format_context(chunks)
        prompt = PRODUCT_TEMPLATE.format(question=question, context=context)

    raw = _call_qwen(prompt)
    text, imgs = _parse_output(raw)
    return format_ret(text, imgs)
