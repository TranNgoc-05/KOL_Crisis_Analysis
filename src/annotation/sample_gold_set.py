from pathlib import Path
import numpy as np
import pandas as pd

# Định vị thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parents[2]
METADATA_DIR = ROOT_DIR / "data" / "metadata"
ANNOTATED_DIR = ROOT_DIR / "data" / "annotated"
ROUNDS_DIR = ANNOTATED_DIR / "gold_rounds"

POSTS_FILE = METADATA_DIR / "final_posts.csv"
INPUT_FILE = ANNOTATED_DIR / "comments_T0_T14_for_annotation.csv"
GOLD_OUT_FILE = ANNOTATED_DIR / "gold_set_1000_raw.csv"
REMAINING_OUT_FILE = ANNOTATED_DIR / "remaining_pool_for_llm.csv"

SEED = 42
TOTAL_GOLD = 1000
N_ROUNDS = 10


def allocate_quotas(counts: pd.Series, total_target: int, min_per_group: int = 1) -> pd.Series:
    """Phân bổ số lượng mẫu theo tỷ trọng sao cho tổng khớp chính xác total_target (Largest Remainder Method)."""
    n_groups = len(counts)
    if total_target < n_groups * min_per_group:
        raise ValueError(f"total_target ({total_target}) nhỏ hơn tổng mức tối thiểu ({n_groups * min_per_group}).")

    base = pd.Series(min_per_group, index=counts.index, dtype=int)
    base = np.minimum(base, counts)
    remaining = total_target - int(base.sum())

    if remaining <= 0:
        return base

    avail = (counts - base).clip(lower=0)
    exact = avail / avail.sum() * remaining
    floor_add = np.floor(exact).astype(int)
    remainder = exact - floor_add

    alloc = base + floor_add
    leftover = total_target - int(alloc.sum())

    if leftover > 0:
        top_idx = remainder.sort_values(ascending=False).index[:leftover]
        alloc.loc[top_idx] += 1

    return alloc


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {INPUT_FILE}")

    ROUNDS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_FILE, dtype=str)

    # Chuẩn hóa khóa và nội dung để khử trùng triệt để
    df["post_id"] = df["post_id"].str.strip()
    df["comment_text_clean"] = df["comment_text_clean"].fillna("").str.strip()
    df = df[df["comment_text_clean"] != ""].copy()

    # 1. Khử trùng tuyệt đối cặp (post_id, comment_text_clean) trên toàn tập [T, T+14]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["post_id", "comment_text_clean"], keep="first").reset_index(drop=True)
    if before_dedup != len(df):
        print(f"[Làm sạch] Đã loại bỏ {before_dedup - len(df):,} dòng trùng lặp (post_id, comment_text_clean).")

    # Cấp lại mã định danh duy nhất sample_uid sau khi đã sạch trùng
    if "sample_uid" in df.columns:
        df = df.drop(columns=["sample_uid"])
    df.insert(0, "sample_uid", [f"CMT_{i:05d}" for i in range(1, len(df) + 1)])

    # Ghép thẳng cột post_url từ final_posts.csv theo post_id
    if "post_url" not in df.columns:
        df_posts = pd.read_csv(POSTS_FILE, dtype=str)
        df_posts["post_id"] = df_posts["post_id"].str.strip()
        post_url_map = df_posts[["post_id", "post_url"]].drop_duplicates(subset=["post_id"])
        df = df.merge(post_url_map, on="post_id", how="left")
        df["post_url"] = df["post_url"].fillna("")

    # 2. Tạo pool bốc Gold Set: khử trùng nội dung câu chữ toàn cục để 400 mẫu không lặp lại câu giống nhau
    df_gold_pool = df[df["event_type"].isin(["Drama", "Positive"])].copy()
    df_gold_pool = df_gold_pool.drop_duplicates(subset=["comment_text_clean"], keep="first").reset_index(drop=True)
    print(f"Pool câu độc nhất dùng bốc Gold Set: {len(df_gold_pool):,} bình luận ({df_gold_pool['event_id'].nunique()} sự kiện)")

    # Bước 1: Tính chỉ tiêu theo event_type (251 Drama + 149 Positive)
    type_counts = df_gold_pool.groupby("event_type").size()
    type_quotas = allocate_quotas(type_counts, TOTAL_GOLD, min_per_group=1)
    print("\n--- PHÂN BỔ THEO NHÓM SỰ KIỆN (EVENT_TYPE) ---")
    for et, q in type_quotas.items():
        print(f"- {et:<10}: {q} mẫu (từ {type_counts[et]:,} bình luận độc nhất)")

    # Bước 2: Phân bổ tiếp xuống từng event_id (tối thiểu 4 mẫu/sự kiện để phủ đều 32 sự kiện)
    sampled_parts = []
    rng = np.random.default_rng(SEED)

    for et, et_quota in type_quotas.items():
        sub_et = df_gold_pool[df_gold_pool["event_type"] == et]
        ev_counts = sub_et.groupby("event_id").size()
        ev_quotas = allocate_quotas(ev_counts, int(et_quota), min_per_group=4)

        for eid, q_ev in ev_quotas.items():
            sub_ev = sub_et[sub_et["event_id"] == eid]
            picked = sub_ev.sample(n=int(q_ev), random_state=int(rng.integers(0, 1_000_000)))
            sampled_parts.append(picked)

    df_gold = pd.concat(sampled_parts, ignore_index=True)

    # Kiểm chứng chắc chắn 1000 mẫu không hề trùng nội dung hay sample_uid
    assert df_gold["sample_uid"].nunique() == TOTAL_GOLD, "Lỗi: Trùng sample_uid trong Gold Set!"
    assert df_gold["comment_text_clean"].nunique() == TOTAL_GOLD, "Lỗi: Trùng nội dung trong Gold Set!"

    # Xáo trộn ngẫu nhiên toàn bộ 1000 mẫu và chia đều thành 10 round (100 mẫu/round) phân tầng theo event_type
    df_gold = df_gold.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df_gold["gold_round"] = 0

    for et in ["Drama", "Positive"]:
        idx_et = df_gold[df_gold["event_type"] == et].index.to_numpy()
        splits = np.array_split(idx_et, N_ROUNDS)
        # for r_idx, chunk in enumerate(splits, start=1):
        for r_idx, chunk in enumerate(splits, start=1): # bắt đầu từ Round 1 -> Round 10
            df_gold.loc[chunk, "gold_round"] = r_idx

    # Sắp xếp lại theo round và giữ đầy đủ cột ngữ cảnh (kèm post_url)
    df_gold = df_gold.sort_values(by=["gold_round", "event_id", "sample_uid"]).reset_index(drop=True)

    annot_cols = [
        "sample_uid", "gold_round", "event_id", "KOL_name", "event_type",
        "post_id", "post_url", "cmt_days_from_T", "post_text", "comment_text_clean"
    ]
    existing_annot_cols = [c for c in annot_cols if c in df_gold.columns]
    df_gold_export = df_gold[existing_annot_cols].copy()

    # Thêm 5 cột trống cho quy trình gán nhãn tay & đối chiếu IAA
    df_gold_export["Ngọc"] = ""
    df_gold_export["Nga"] = ""
    df_gold_export["Luân"] = ""
    df_gold_export["label"] = ""
    df_gold_export["note"] = ""

    df_gold_export.to_csv(GOLD_OUT_FILE, index=False, encoding="utf-8-sig")

    # Xuất riêng từng file round (100 mẫu/file)
    print("\n--- CHI TIẾT 10 ROUND GÁN NHÃN GOLD SET (100 MẪU/ROUND) ---")
    for r in range(1, N_ROUNDS + 1):
        df_r = df_gold_export[df_gold_export["gold_round"] == r].copy()
        round_path = ROUNDS_DIR / f"gold_round_{r}.csv"
        df_r.to_csv(round_path, index=False, encoding="utf-8-sig")
        dist = df_r["event_type"].value_counts().to_dict()
        print(f"- Round {r} ({round_path.name}): {len(df_r)} mẫu | Cơ cấu: {dist}")

    # Xuất tập dữ liệu còn lại (đã khử trùng (post_id, comment_text_clean) & loại 1000 mẫu Gold)
    gold_uids = set(df_gold_export["sample_uid"])
    df_remaining = df[~df["sample_uid"].isin(gold_uids)].reset_index(drop=True)
    df_remaining.to_csv(REMAINING_OUT_FILE, index=False, encoding="utf-8-sig")

    print("\n=== HOÀN TẤT BỐC MẪU GOLD SET ===")
    print(f"- File tổng hợp 1000 mẫu Gold Set : {GOLD_OUT_FILE} (1000 câu độc nhất 100%)")
    print(f"- Thư mục chia 10 round (100 mẫu) : {ROUNDS_DIR}")
    print(f"- Tập còn lại chờ LLM gán nhãn   : {REMAINING_OUT_FILE} ({len(df_remaining):,} dòng)")


if __name__ == "__main__":
    main()