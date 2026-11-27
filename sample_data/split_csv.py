"""把 raw_data.csv 按每 100 条评论切分成多个 CSV 文件。

- 源文件为 UTF-8 / CRLF，评论正文中可能含换行且未加引号，
  导致一条记录被拆成多行；这里会先把这类碎片行合并回一条记录。
- 输出目录：split_100/，文件名 raw_data_part001.csv ...
- 每个输出文件都带表头，编码与原文件保持一致（UTF-8 无 BOM）。
"""

import csv
import io
import os

SRC = "raw_data.csv"
OUT_DIR = "split_100"
CHUNK = 100
NCOL = 8


def load_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows


def repair(rows):
    """合并被换行拆散的记录，返回 8 列的数据行列表（不含表头）。"""
    if len(rows[0]) != NCOL:
        raise ValueError("表头列数异常")
    header = rows[0]
    fixed, pending = [], []
    for row in rows[1:]:
        if len(row) == NCOL and not pending:
            fixed.append(row)
            continue
        pending.append(row)
        total = sum(len(r) for r in pending)
        if total >= NCOL:
            fields = [f for r in pending for f in r]
            # 前 3 列来自记录头，后 4 列来自记录尾，中间是评论正文
            merged = fields[:3] + ["\n".join(fields[3:len(fields) - 4])] + fields[-4:]
            fixed.append(merged)
            pending = []
    if pending:
        raise ValueError(f"末尾存在无法修复的残行：{pending}")
    return header, fixed


def main():
    header, data = repair(load_rows(SRC))
    os.makedirs(OUT_DIR, exist_ok=True)

    parts = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
    for idx, chunk in enumerate(parts, 1):
        path = os.path.join(OUT_DIR, f"raw_data_part{idx:03d}.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(chunk)

    print(f"有效评论 {len(data)} 条，切分为 {len(parts)} 个文件 -> {OUT_DIR}/")
    print(f"每个文件条数：{CHUNK}，最后一个文件 {len(parts[-1])} 条")


if __name__ == "__main__":
    main()
