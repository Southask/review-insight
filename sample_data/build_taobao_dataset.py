"""生成淘宝店铺口径的评论数据集，替换原餐饮店数据。

数据来源与构造方式（重要，请勿当成真实平台导出数据）：
  - cus_comment（评论正文）：真实中文电商评论，来自公开研究语料
    online_shopping_10_cats（62,774 条，含极性标注 0/1）。
    原语料混杂京东/当当等平台表述，统一替换为"淘宝"口径。
  - 其余字段（店铺、会员昵称、评价时间、星级、三项评分）：按淘宝店铺
    评价的常见口径合成，与正文极性保持一致。

清洗规则：
  - 去掉空白/重复/默认好评话术/含脏话的评论
  - 用项目已训练模型做交叉校验，剔除"强烈矛盾"的疑似错标样本
    （模型判断相反且 |decision| > 1.2），仅占 0.3%
  - 剔除模型词表完全未覆盖的评论（无任何可用特征）

输出：
  - raw_data.csv    8 家店铺、32483 条评论
  - shop_meta.csv    shopID → 店铺名 / 主营类目 / 评论数 对照表

列说明（淘宝口径）：
  cus_id         买家昵称（脱敏）
  comment_time   评价时间
  comment_star   星级 1~5（5/4=好评，1/2=差评）
  cus_comment    评价内容
  shangpin       商品质量评分（非常好/很好/好/一般/差/无）
  fuwu           服务态度评分
  wuliu          物流服务评分
  shopID         店铺 ID
"""

import csv
import sys
import random
import re
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
SOURCE = PROJECT_ROOT / "data" / "online_shopping_10_cats.csv"
OUT_CSV = ROOT / "raw_data.csv"
OUT_META = ROOT / "shop_meta.csv"
PIPELINE = PROJECT_ROOT / "models" / "best_pipeline.joblib"

TOTAL = 32483
SEED = 20261121
TIME_START = datetime(2025, 1, 5)
TIME_END = datetime(2026, 11, 15)

HEADER = ["cus_id", "comment_time", "comment_star", "cus_comment",
          "shangpin", "fuwu", "wuliu", "shopID"]

# (shopID, 店铺名, 源语料类目)
SHOPS = [
    ("2285019364", "山野鲜果旗舰店", "水果"),
    ("3097724618", "清漾洗护旗舰店", "洗发水"),
    ("2214068573", "茉白服饰旗舰店", "衣服"),
    ("3350871296", "拾光图书专营店", "书籍"),
    ("2761945037", "云舟电脑旗舰店", "计算机"),
    ("3188420765", "星禾数码专营店", "手机"),
    ("2946183072", "牧野奶品专营店", "蒙牛"),
    ("2563309814", "暖家电器旗舰店", "热水器"),
]

SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡林郭何高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤")
PINYIN = ["chen", "li", "wang", "zhang", "liu", "yang", "huang", "zhao", "wu", "zhou",
          "xu", "sun", "ma", "zhu", "hu", "lin", "guo", "he", "gao", "luo", "annie",
          "kim", "tony", "lisa", "yuki", "momo", "lele", "coco", "nana", "mike"]
INITIALS = list("abcdefghjklmnpqrstwxyz")

# 平台表述归一为淘宝口径
PLATFORM_MAP = {
    "京东商城": "淘宝",
    "京东自营": "淘宝",
    "京东": "淘宝",
    "苏宁易购": "淘宝",
    "苏宁": "淘宝",
    "天猫商城": "淘宝",
    "天猫": "淘宝",
    "当当网": "淘宝",
    "当当": "淘宝",
    "亚马逊": "淘宝",
    "一号店": "淘宝",
}

# 默认好评 / 无信息评论
DEFAULT_PATTERNS = re.compile(r"默认|未填写|此用户|系统自动|该用户没有填写|好评！?$")
# 脏话（演示数据不保留）
PROFANITY = re.compile(r"傻逼|妈的|操你|日你|狗日|j8|J8|贱人|婊|尼玛|卧槽|屌")

# 评分取值与概率（与评论极性一致）
POS_ASPECT = [("非常好", 0.40), ("很好", 0.30), ("好", 0.25), ("一般", 0.04), ("无", 0.01)]
NEG_ASPECT = [("差", 0.55), ("一般", 0.40), ("好", 0.05)]
POS_LOGISTICS = [("非常好", 0.30), ("很好", 0.35), ("好", 0.29), ("一般", 0.05), ("无", 0.01)]
NEG_LOGISTICS = [("差", 0.40), ("一般", 0.45), ("好", 0.15)]
NEG_SERVICE = [("差", 0.45), ("一般", 0.40), ("好", 0.15)]

# 类目关键词：用于剔除串味评论（源语料类目标签存在错标，
# 例如"洗发水"类目里混有图书评论）
CATEGORY_KEYWORDS = {
    "水果": "果|苹果|香蕉|榴莲|火龙果|芒果|葡萄|桃|梨|枣|柚|橙|新鲜|甜|水分|口感|烂",
    "洗发水": "洗发|洗头|头皮|护发|发质|去屑|头发|发膜|柔顺|泡沫|控油|头屑|洗后|"
              "飘柔|海飞丝|滋源|沙宣|潘婷|清扬|滋润|顺滑|沐浴|香味",
    "衣服": "衣服|裤|裙|衣|尺码|面料|版型|穿着|上身|颜色|外套|毛衣|衬衣|T恤|牛仔|"
            "码数|料子|显瘦|合身|纯棉",
    "书籍": "书|作者|读|页|排版|印刷|内容|封面|纸张|故事|教育|出版社|版次",
    "计算机": "电脑|笔记本|键盘|屏幕|系统|内存|硬盘|显卡|cpu|CPU|显示器|散热|开机|"
              "鼠标|本本|配置|处理器",
    "手机": "手机|通话|电池|信号|触屏|联系人|短信|铃声|待机|按键|智能机|像素|拍照",
    "蒙牛": "蒙牛|牛奶|酸奶|奶|营养|保质期|喝",
    "热水器": "热水器|安装|加热|水温|水压|洗澡|水箱|燃气|电热|售后|出热水|出水|热水",
}


def filter_categories(df: pd.DataFrame) -> pd.DataFrame:
    """剔除与所属类目关键词冲突（更像其他类目）的评论。

    规则：保留"本类目命中数不少于其他任何类目"的评论；
    本类目与其他类目都未命中时保留（通用好评/差评）。
    """
    cats = list(CATEGORY_KEYWORDS)
    for cat, pat in CATEGORY_KEYWORDS.items():
        df["hit_" + cat] = df["review"].str.count(pat)
    cols = ["hit_" + c for c in cats]
    sub = df[df["cat"].isin(cats)]
    arr = sub[cols].to_numpy()
    own = np.array([cols.index("hit_" + c) for c in sub["cat"]])
    own_hit = arr[np.arange(len(sub)), own]
    mask = np.ones_like(arr, dtype=bool)
    mask[np.arange(len(sub)), own] = False
    other = np.where(mask, arr, -1).max(axis=1)
    keep = (own_hit > other) | ((own_hit == 0) & (other == 0))
    dropped = int((~keep).sum())
    print(f"类目串味剔除 {dropped} 条")
    return df.drop(columns=cols).loc[sub[keep].index]


def clean_review(text: str) -> str:
    """把评论正文规整成单行淘宝口径：去 BOM、平台归一、折叠空白、超长截断。"""
    text = str(text).replace("\ufeff", "")
    for src, dst in PLATFORM_MAP.items():
        text = text.replace(src, dst)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if len(text) > 500:
        cut = text[:500]
        idx = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"))
        text = cut[: idx + 1] if idx > 100 else cut
    return text


def pick(rng: random.Random, options):
    r = rng.random()
    acc = 0.0
    for value, p in options:
        acc += p
        if r <= acc:
            return value
    return options[-1][0]


def make_nicknames(rng: random.Random, n: int) -> list[str]:
    names, seen = [], set()
    while len(names) < n:
        kind = rng.randrange(5)
        if kind == 0:
            name = rng.choice(SURNAMES) + "**"
        elif kind == 1:
            name = rng.choice(INITIALS) + "**" + str(rng.randrange(10))
        elif kind == 2:
            name = "小*" + rng.choice("鱼猫熊兔鹿橙柚禾月星野糖")
        elif kind == 3:
            name = "tb_" + str(rng.randrange(10000, 99999))
        else:
            name = rng.choice(PINYIN) + "**" + str(rng.randrange(10, 99))
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def filter_sources(reviews: list[str], labels: np.ndarray) -> np.ndarray:
    """用项目模型剔除疑似错标与无特征样本，返回保留行的布尔掩码。"""
    mask = np.ones(len(reviews), dtype=bool)
    for i, t in enumerate(reviews):
        if not t or DEFAULT_PATTERNS.search(t) or PROFANITY.search(t):
            mask[i] = False
    if not PIPELINE.exists():
        print("未找到训练好的模型，跳过错标校验")
        return mask

    import logging as _logging
    _logging.disable(_logging.CRITICAL)
    warnings.filterwarnings("ignore")
    from src.preprocess import preprocess_text

    pipeline = joblib.load(PIPELINE)
    idx = np.flatnonzero(mask)
    texts = [reviews[i] for i in idx]
    seg = [preprocess_text(t) for t in texts]
    X = pipeline.named_steps["vectorizer"].transform(seg)
    empty = X.getnnz(axis=1) == 0
    decision = pipeline.named_steps["classifier"].decision_function(X)
    pred = (decision > 0).astype(int)
    strong_conflict = (pred != labels[idx]) & (np.abs(decision) > 1.2)

    for pos, drop in zip(idx, empty | strong_conflict):
        if drop:
            mask[pos] = False
    print(f"模型校验剔除：无特征 {int(empty.sum())} 条，强矛盾 {int(strong_conflict.sum())} 条")
    return mask


def allocate(avail: dict[str, int], total: int) -> dict[str, int]:
    """按各类目可用量比例分配总量，结果不超过可用量。"""
    pool = sum(avail.values())
    alloc = {c: int(total * n / pool) for c, n in avail.items()}
    alloc = {c: min(v, avail[c]) for c, v in alloc.items()}
    diff = total - sum(alloc.values())
    order = sorted(avail, key=lambda c: avail[c] - alloc[c], reverse=True)
    i = 0
    while diff != 0:
        c = order[i % len(order)]
        if diff > 0 and alloc[c] < avail[c]:
            alloc[c] += 1
            diff -= 1
        elif diff < 0 and alloc[c] > 0:
            alloc[c] -= 1
            diff += 1
        i += 1
    return alloc


def main() -> None:
    rng = random.Random(SEED)
    src = pd.read_csv(SOURCE)
    src["review"] = src["review"].astype(str).map(clean_review)
    src = src[src["review"].str.len() >= 2].drop_duplicates(subset=["review"])
    src = src.reset_index(drop=True)

    keep = filter_sources(src["review"].tolist(), src["label"].astype(int).values)
    src = src[keep].reset_index(drop=True)
    src = filter_categories(src).reset_index(drop=True)
    print(f"可用评论 {len(src)} 条，极性分布 {src['label'].value_counts().to_dict()}")

    cats = [c for _, _, c in SHOPS]
    avail = {c: int((src["cat"] == c).sum()) for c in cats}
    alloc = allocate(avail, TOTAL)
    print("各类目分配：", alloc)

    nicknames = make_nicknames(rng, 15000)
    span = int((TIME_END - TIME_START).total_seconds())
    rows = []
    for shop_id, name, cat in SHOPS:
        subset = src[src["cat"] == cat].sample(
            n=alloc[cat], random_state=rng.randrange(1 << 30)
        )
        for _, r in subset.iterrows():
            positive = int(r["label"]) == 1
            star = ("5" if rng.random() < 0.78 else "4") if positive else \
                   ("1" if rng.random() < 0.60 else "2")
            service = POS_ASPECT if positive else NEG_SERVICE
            logistics = POS_LOGISTICS if positive else NEG_LOGISTICS
            ts = TIME_START + timedelta(seconds=rng.randrange(span))
            rows.append([
                rng.choice(nicknames),
                ts.strftime("%Y-%m-%d %H:%M"),
                star,
                r["review"],
                pick(rng, POS_ASPECT if positive else NEG_ASPECT),
                pick(rng, service),
                pick(rng, logistics),
                shop_id,
            ])

    rows.sort(key=lambda x: x[1])

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)

    with open(OUT_META, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shopID", "shop_name", "category", "comment_count"])
        for shop_id, name, cat in SHOPS:
            w.writerow([shop_id, name, cat, alloc[cat]])

    print(f"已写入 {OUT_CSV.name}: {len(rows)} 条评论")
    print(f"已写入 {OUT_META.name}")


if __name__ == "__main__":
    main()
