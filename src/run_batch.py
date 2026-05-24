import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from src.retriever import retrieve, is_general_cs
from src.generator import generate_answer

QUESTIONS_PATH = Path("data/questions/questions.csv")
SUBMISSIONS_DIR = Path("data/submissions")
CHECKPOINT_PATH = SUBMISSIONS_DIR / "checkpoint.json"

MAX_WORKERS = 5  # 并发数，可调高（注意 API 限速）

_lock = threading.Lock()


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
            clean = ''.join(c for c in ret if ord(c) <= 0xFFFF)
            writer.writerow([qid, clean.replace("\n", " ").replace("\r", "").strip()])
    print(f"\n提交文件已生成: {out_path}  ({len(results)} 条)")
    return out_path


def _process_one(q: dict) -> tuple[str, str]:
    """单题处理，在线程中运行"""
    qid = q["id"]
    question = q["question"]
    try:
        general = is_general_cs(question)
        if general:
            ret = generate_answer(question, is_general=True, chunks=[])
        else:
            chunks = retrieve(question, top_k=5)
            ret = generate_answer(question, is_general=False, chunks=chunks)
        return qid, ret
    except Exception as e:
        print(f"\n[ERROR] 题目 {qid}: {e}")
        return qid, "抱歉，暂时无法回答您的问题，请联系人工客服。"


def run():
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    results = load_checkpoint()

    remaining = [q for q in questions if q["id"] not in results]
    print(f"共 {len(questions)} 题，已完成 {len(results)} 题，剩余 {len(remaining)} 题")
    print(f"并发数: {MAX_WORKERS}")

    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_process_one, q): q for q in remaining}
        with tqdm(total=len(remaining)) as pbar:
            for future in as_completed(futures):
                qid, ret = future.result()
                with _lock:
                    results[qid] = ret
                    completed += 1
                    if completed % 10 == 0:
                        save_checkpoint(results)
                pbar.update(1)

    save_checkpoint(results)
    return write_submission(results)


if __name__ == "__main__":
    run()
