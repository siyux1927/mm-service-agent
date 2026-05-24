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
