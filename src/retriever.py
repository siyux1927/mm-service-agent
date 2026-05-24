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
