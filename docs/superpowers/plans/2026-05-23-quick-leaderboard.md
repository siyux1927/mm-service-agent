# 多模态客服智能体 快速打榜 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 对 ~400 道客服问题生成高质量带图片引用的答案，输出 CSV 提交打榜。

**Architecture:** 手册 TXT 已内嵌 `<PIC>` 标记 + 图片 ID 列表（JSON 格式）→ 解析后按段落分块建 BM25 索引 → 检索 Top-5 块（含对应图片 ID）→ Qwen-Max 生成答案（保留 `<PIC>` 结构）→ 格式化输出 CSV。

**Tech Stack:** Python 3.10+, rank_bm25, jieba, dashscope (Qwen-Max), pandas, tqdm

---

### Task 1: 项目初始化

**Files:**
- Create: `requirements.txt`
- Create: `data/questions/`, `data/index/`, `data/submissions/` (目录)
- Create: `src/__init__.py`

- [ ] **Step 1: 创建目录结构**

```bash
cd /Users/siyux1927/local/agents-learn/mm-service-agent
mkdir -p data/questions data/index data/submissions src
touch src/__init__.py
```

- [ ] **Step 2: 移动题目文件**

```bash
mv question_public-357524.csv data/questions/questions.csv
mv submission_example-274701.csv data/questions/submission_example.csv
```

- [ ] **Step 3: 创建 requirements.txt**

```
rank_bm25==0.2.2
jieba==0.42.1
dashscope>=1.20.0
pandas==2.2.2
tqdm==4.66.4
```

- [ ] **Step 4: 安装依赖**

```bash
pip install -r requirements.txt
```

Expected: 所有包安装成功，无报错。

---

### Task 2: 手册解析器（保留 `<PIC>` + 图片 ID 映射）

**Files:**
- Create: `src/manual_parser.py`

> **关键发现**：手册 TXT 文件是 JSON 格式 `["text with <PIC>...", ["img_id1", ...]]`，第一个元素是带 `<PIC>` 占位符的文本，第二个元素是按顺序排列的图片 ID 列表。

- [ ] **Step 1: 创建 src/manual_parser.py**

```python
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

    # 2. 按段落分割
    paragraphs = re.split(r"\n{2,}", indexed_text)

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
```

- [ ] **Step 2: 验证解析正确**

在 Python 交互模式或临时脚本中运行：

```python
import sys
sys.path.insert(0, ".")
from src.manual_parser import parse_manual, chunk_with_images
from pathlib import Path

text, imgs = parse_manual(Path("手册/电钻手册.txt"))
print(f"文本长度: {len(text)}, 图片数: {len(imgs)}")
print(f"<PIC> 数量: {text.count('<PIC>')}")
print(f"图片数匹配: {text.count('<PIC>') == len(imgs)}")  # 应为 True

chunks = chunk_with_images(text, imgs, source="电钻手册")
print(f"分块数: {len(chunks)}")
# 检查第一个含图片的块
for c in chunks:
    if c["images"]:
        print(f"示例块: {c['text'][:100]} → 图片: {c['images'][:3]}")
        break
```

Expected:
```
文本长度: XXXX, 图片数: 26
<PIC> 数量: 26
图片数匹配: True
分块数: XX
示例块: ...DCB107、DCB112 电池组充电中<PIC>... → 图片: ['drill0_04', 'drill0_05', 'drill0_06']
```

---

### Task 3: 建 BM25 索引

**Files:**
- Create: `src/build_index.py`

- [ ] **Step 1: 创建 src/build_index.py**

```python
import pickle
from pathlib import Path
import jieba
from rank_bm25 import BM25Okapi
from src.manual_parser import load_all_chunks

INDEX_DIR = Path("data/index")


def build_index():
    print("加载手册分块...")
    chunks = load_all_chunks()
    print(f"共 {len(chunks)} 个分块，开始分词...")

    tokenized = [list(jieba.cut(c["text"])) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(INDEX_DIR / "index.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)

    print(f"索引已保存至 data/index/index.pkl")
    print(f"总块数: {len(chunks)}")


if __name__ == "__main__":
    build_index()
```

- [ ] **Step 2: 运行建索引**

```bash
python src/build_index.py
```

Expected 输出：
```
加载手册分块...
  解析: VR头显手册.txt
    → XX 块，XX 张图片
  ...
共 XXXX 个分块，开始分词...
索引已保存至 data/index/index.pkl
总块数: XXXX
```

Expected: `data/index/index.pkl` 生成，大小 > 1MB。

---

### Task 4: 检索模块

**Files:**
- Create: `src/retriever.py`

- [ ] **Step 1: 创建 src/retriever.py**

```python
import pickle
import jieba
from pathlib import Path

INDEX_PATH = Path("data/index/index.pkl")
_cache: dict = {}

GENERAL_CS_KEYWORDS = {
    "退换货", "退款", "退货", "换货", "运费", "快递", "物流", "发货",
    "售后", "维修", "质保", "保修", "发票", "开票", "优惠", "折扣",
    "价格", "付款", "支付", "揽收", "签收", "配送", "乡镇", "偏远",
    "催单", "投诉", "客服", "联系", "电话", "邮箱",
}


def _load():
    if "data" not in _cache:
        with open(INDEX_PATH, "rb") as f:
            _cache["data"] = pickle.load(f)
    return _cache["data"]


def is_general_cs(question: str) -> bool:
    """判断是否为通用客服问题（无需查手册）"""
    return any(kw in question for kw in GENERAL_CS_KEYWORDS)


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    检索最相关的手册块。
    返回: [{"text": ..., "images": [...], "source": ...}, ...]
    """
    data = _load()
    bm25 = data["bm25"]
    chunks = data["chunks"]

    tokens = list(jieba.cut(query))
    scores = bm25.get_scores(tokens)

    indexed = sorted(enumerate(scores), key=lambda x: -x[1])
    top = [chunks[i] for i, s in indexed[:top_k] if s > 0]
    return top
```

- [ ] **Step 2: 验证检索效果**

```python
import sys
sys.path.insert(0, ".")
from src.retriever import retrieve, is_general_cs

# 产品问题
results = retrieve("DCB107电钻指示灯闪烁含义")
print(f"检索块数: {len(results)}")
if results:
    print(f"Top1 来源: {results[0]['source']}")
    print(f"Top1 文本: {results[0]['text'][:120]}")
    print(f"Top1 图片: {results[0]['images'][:5]}")

# 通用问题分类
print(is_general_cs("退换货需要运费吗"))    # True
print(is_general_cs("电钻指示灯什么意思"))  # False
```

Expected:
```
检索块数: 5
Top1 来源: 电钻手册
Top1 文本: DCB107、DCB112 电池组充电中<PIC>...
Top1 图片: ['drill0_04', 'drill0_05', 'drill0_06']
True
False
```

---

### Task 5: 答案生成模块

**Files:**
- Create: `src/generator.py`

- [ ] **Step 1: 确认 DASHSCOPE_API_KEY 已配置**

```bash
echo $DASHSCOPE_API_KEY
```

如未设置：
```bash
export DASHSCOPE_API_KEY="sk-your_key_here"
```

- [ ] **Step 2: 创建 src/generator.py**

```python
import os
import json
import re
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
6. 通用客服问题（退换货/物流/售后/价格等）直接用常识回答，无需图片"""

PRODUCT_TEMPLATE = """用户问题：
{question}

参考手册内容（已按相关性排序，其中 <PIC> 表示对应位置有图示）：
{context}

请详细回答用户问题。直接引用或改写手册中的 <PIC> 位置，最后写 IMAGES: [引用的图片ID列表]。"""

GENERAL_TEMPLATE = """用户问题：
{question}

请以专业友好的客服身份回答，覆盖所有子问题。结尾写 IMAGES: []"""


def _format_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        imgs_str = f"\n[关联图片: {c['images']}]" if c["images"] else ""
        parts.append(f"[来源: {c['source']}]{imgs_str}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _call_qwen(user_prompt: str) -> str:
    response = Generation.call(
        model="qwen-max",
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
```

- [ ] **Step 3: 测试单题生成**

```python
import sys
sys.path.insert(0, ".")
from src.retriever import retrieve, is_general_cs
from src.generator import generate_answer

# 测试通用客服
q = "退换货需要自己承担运费吗？"
ret = generate_answer(q, is_general=True, chunks=[])
print("通用客服:", ret[:150])
print()

# 测试产品问题
q = "我的DCB107电钻指示灯闪烁时代表什么含义？"
chunks = retrieve(q)
ret = generate_answer(q, is_general=False, chunks=chunks)
print("产品问题:", ret[:200])
```

Expected:
- 通用客服：返回友好文字，结尾含 `IMAGES: []`（已被解析移除）
- 产品问题：返回含 `<PIC>` 的答案 + `["drill0_04", ...]` 格式的图片列表

---

### Task 6: 批量主程序（断点续跑）

**Files:**
- Create: `src/run_batch.py`

- [ ] **Step 1: 创建 src/run_batch.py**

```python
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from src.retriever import retrieve, is_general_cs
from src.generator import generate_answer

QUESTIONS_PATH = Path("data/questions/questions.csv")
SUBMISSIONS_DIR = Path("data/submissions")
CHECKPOINT_PATH = SUBMISSIONS_DIR / "checkpoint.json"


def load_questions() -> list[dict]:
    rows = []
    with open(QUESTIONS_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({"id": row["id"], "question": row["question"].strip('"')})
    return rows


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(results: dict):
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def write_submission(results: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = SUBMISSIONS_DIR / f"result_{ts}.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "ret"])
        for qid, ret in sorted(results.items(), key=lambda x: int(x[0])):
            writer.writerow([qid, ret])
    print(f"\n提交文件已生成: {out_path}  ({len(results)} 条)")
    return out_path


def run():
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    results = load_checkpoint()

    remaining = [q for q in questions if q["id"] not in results]
    print(f"共 {len(questions)} 题，已完成 {len(results)} 题，剩余 {len(remaining)} 题")

    for q in tqdm(remaining):
        qid = q["id"]
        question = q["question"]
        try:
            general = is_general_cs(question)
            if general:
                ret = generate_answer(question, is_general=True, chunks=[])
            else:
                chunks = retrieve(question, top_k=5)
                ret = generate_answer(question, is_general=False, chunks=chunks)
            results[qid] = ret
        except Exception as e:
            print(f"\n[ERROR] 题目 {qid}: {e}")
            results[qid] = "抱歉，暂时无法回答您的问题，请联系人工客服。"

        if int(qid) % 10 == 0:
            save_checkpoint(results)
        time.sleep(0.3)  # 避免 API 限速

    save_checkpoint(results)
    return write_submission(results)


if __name__ == "__main__":
    run()
```

- [ ] **Step 2: 先跑前 3 题验证格式**

```bash
python - <<'EOF'
import sys, csv
sys.path.insert(0, ".")
from src.retriever import retrieve, is_general_cs
from src.generator import generate_answer

with open("data/questions/questions.csv") as f:
    rows = list(csv.DictReader(f))[:3]

for row in rows:
    q = row["question"].strip('"')
    g = is_general_cs(q)
    chunks = [] if g else retrieve(q)
    ret = generate_answer(q, g, chunks)
    print(f"--- ID {row['id']} ---")
    print(f"问题: {q[:60]}")
    print(f"答案: {ret[:120]}")
    print()
EOF
```

Expected: 3 行输出，答案非空，格式合理。产品类答案含图片 ID 列表。

- [ ] **Step 3: 运行全量批处理**

```bash
python src/run_batch.py
```

Expected: tqdm 进度条跑完全部题目，生成 `data/submissions/result_YYYYMMDD_HHmm.csv`。
中断后重新运行可自动从断点继续。

- [ ] **Step 4: 验证提交文件格式**

```bash
python - <<'EOF'
import csv, glob
latest = sorted(glob.glob("data/submissions/result_*.csv"))[-1]
with open(latest) as f:
    rows = list(csv.reader(f))
print(f"总行数（含表头）: {len(rows)}")
print(f"非空答案数: {sum(1 for r in rows[1:] if r[1].strip())}")
print("前 3 行示例:")
for r in rows[:4]:
    print(r[0], "|", r[1][:80] if len(r) > 1 else "MISSING")
EOF
```

Expected:
```
总行数（含表头）: 417
非空答案数: 416
前 3 行示例:
id | ret
1 | 您好，我们支持7天无理由退换货...
2 | ...
```

---

### Task 7: 提分迭代（打榜后可选）

> 首次提交后若分数 < 4.0，依次执行以下优化。

**Files:**
- Modify: `src/generator.py` (优化 prompt)
- Modify: `src/retriever.py` (增加多问题拆分)

- [ ] **Step 1: 优化 Prompt — 强调多子问题逐一作答**

在 `generator.py` 的 `SYSTEM_PROMPT` 中，将第 1 条改为：

```python
"1. 用户可能同时提出多个问题，必须识别并逐一完整作答，不能遗漏任何子问题"
```

- [ ] **Step 2: 增加检索块数（top_k 5 → 8）**

在 `run_batch.py` 中将：
```python
chunks = retrieve(question, top_k=5)
```
改为：
```python
chunks = retrieve(question, top_k=8)
```

- [ ] **Step 3: 重跑并提交新版本**

删除断点文件重新跑：
```bash
rm data/submissions/checkpoint.json
python src/run_batch.py
```

---

## 文件结构总览

```
mm-service-agent/
├── 手册/                        ← 原始数据（不动）
│   ├── *.txt                    ← JSON 格式 ["text<PIC>...", ["img_id",...]]
│   └── 插图/                    ← PNG/JPG 图片
├── data/
│   ├── questions/
│   │   ├── questions.csv        ← 题目文件 (id, question)
│   │   └── submission_example.csv
│   ├── index/
│   │   └── index.pkl            ← BM25 索引（自动生成）
│   └── submissions/
│       ├── checkpoint.json      ← 断点文件（自动生成）
│       └── result_YYYYMMDD_HHmm.csv  ← 提交文件
├── src/
│   ├── __init__.py
│   ├── manual_parser.py         ← 解析手册 TXT + 分块（保留图片映射）
│   ├── build_index.py           ← 建 BM25 索引
│   ├── retriever.py             ← 检索 + 通用问题分类
│   └── generator.py             ← Qwen API + 答案生成 + 格式化
│   └── run_batch.py             ← 主入口：批量跑题 + 断点续跑
├── requirements.txt
└── docs/
```
