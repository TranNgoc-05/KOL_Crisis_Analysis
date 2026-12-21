# Chức năng: Stage 1 - Làm sạch kỹ thuật, ánh xạ Event & tách cửa sổ [T, T+14] (Chạy trước gán nhãn)

import re
import argparse
import unicodedata
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

METADATA_DIR = DATA_DIR / "metadata"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATED_DIR = DATA_DIR / "annotated"


class Stage1WindowProcessor:
    """Bộ xử lý Stage 1: Làm sạch kỹ thuật ban đầu và trích xuất dữ liệu trong cửa sổ [T, T+14]."""

    @staticmethod
    def basic_technical_clean(text: str) -> str:
        """Chuẩn hóa Unicode NFC, xóa URL rác và gom khoảng trắng thừa (giữ nguyên tên riêng & dấu câu)."""
        if pd.isna(text):
            return ""
        s = unicodedata.normalize("NFC", str(text))
        s = re.sub(r"https?://\S+|www\.\S+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def _norm_kol_key(s: str) -> str:
        s = re.sub(r"\s+", " ", str(s or "")).strip().lower()
        return re.sub(r"\s*\(.*?\)", "", s).strip()

    def run(
        self,
        posts_filename: str = "final_posts.csv",
        events_filename: str = "33_Ground_Truth_Events.csv",
        comments_filename: str = "final_comments_raw.csv",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

        posts_path = METADATA_DIR / posts_filename
        events_path = METADATA_DIR / events_filename
        comments_path = RAW_DIR / comments_filename

        df_posts = pd.read_csv(posts_path, dtype="string")
        df_comments = pd.read_csv(comments_path, dtype="string")
        df_events = pd.read_csv(events_path, dtype="string")

        df_posts["post_id"] = df_posts["post_id"].fillna("").str.strip()
        df_comments["post_id"] = df_comments["post_id"].fillna("").str.strip()

        has_cid = "comment_id" in df_comments.columns
        if has_cid:
            df_comments["comment_id"] = df_comments["comment_id"].fillna("").str.strip()

        commenter_col = next(
            (c for c in ["commenter_id", "author_id", "user_id"] if c in df_comments.columns),
            None,
        )
        if commenter_col:
            df_comments[commenter_col] = df_comments[commenter_col].fillna("").str.strip()

        # 1. Làm sạch kỹ thuật & khử trùng lặp
        df_comments["comment_text_raw"] = df_comments["comment_text"].fillna("")
        df_comments["comment_text_clean"] = df_comments["comment_text_raw"].map(self.basic_technical_clean)

        empty_mask = (df_comments["comment_text_clean"] == "") | (df_comments["post_id"] == "")
        if has_cid:
            empty_mask = empty_mask | (df_comments["comment_id"] == "")
            dup_cid_mask = (~empty_mask) & df_comments.duplicated(subset=["comment_id"], keep="first")
        else:
            dup_cid_mask = pd.Series(False, index=df_comments.index)

        if commenter_col:
            has_author = df_comments[commenter_col] != ""
            dup_author_cmt_mask = (
                (~empty_mask)
                & (~dup_cid_mask)
                & has_author
                & df_comments.duplicated(subset=["post_id", commenter_col, "comment_text_clean"], keep="first")
            )
        elif not has_cid:
            dup_author_cmt_mask = (~empty_mask) & df_comments.duplicated(
                subset=["post_id", "comment_text_clean"], keep="first"
            )
        else:
            dup_author_cmt_mask = pd.Series(False, index=df_comments.index)

        remove_mask = empty_mask | dup_cid_mask | dup_author_cmt_mask

        df_removed = df_comments[remove_mask].copy()
        removed_log_path = PROCESSED_DIR / "final_comments_removed_log.csv"
        if not df_removed.empty:
            df_removed["ly_do_xoa"] = ""
            df_removed.loc[empty_mask[remove_mask], "ly_do_xoa"] = "Rỗng nội dung hoặc thiếu ID"
            df_removed.loc[dup_cid_mask[remove_mask], "ly_do_xoa"] = "Trùng comment_id"
            df_removed.loc[dup_author_cmt_mask[remove_mask], "ly_do_xoa"] = (
                f"Trùng ({commenter_col}, post_id, nội dung)" if commenter_col else "Trùng (post_id, nội dung)"
            )
            df_removed.to_csv(removed_log_path, index=False, encoding="utf-8-sig")

        df_comments = df_comments[~remove_mask].reset_index(drop=True)
        cleaned_path = PROCESSED_DIR / "final_comments_cleaned.csv"
        df_comments.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

        print(f"[Stage 1 - Clean] Còn {len(df_comments):,} bình luận sạch (đã xóa {int(remove_mask.sum()):,} dòng).")
        print(f"  -> Đã lưu: {cleaned_path}")

        # 2. Ánh xạ KOL - Event - Post - Comment
        anchor_col = "anchor_date" if "anchor_date" in df_events.columns else "Cột mốc T (anchor_date)"
        eid_col = "event_id" if "event_id" in df_events.columns else "ID Sự kiện (event_id)"
        etype_col = "event_type" if "event_type" in df_events.columns else "Phân loại sự kiện (event_type)"

        df_events["kol_key"] = df_events["KOL_name"].map(self._norm_kol_key)
        df_events_renamed = df_events.rename(
            columns={
                eid_col: "event_id",
                etype_col: "event_type",
                anchor_col: "anchor_date",
            }
        )

        df_posts["kol_key"] = df_posts["target_entity"].map(self._norm_kol_key)
        df_posts_enriched = df_posts.merge(
            df_events_renamed[["kol_key", "event_id", "KOL_name", "event_type", "anchor_date"]].drop_duplicates("kol_key"),
            on="kol_key",
            how="left",
        )

        unmatched_kols = df_posts_enriched[df_posts_enriched["event_id"].isna()]["target_entity"].unique()
        if len(unmatched_kols) > 0:
            print(f"[Cảnh báo] target_entity chưa khớp với {events_filename}: {unmatched_kols}")

        meta_cols = [
            c
            for c in [
                "post_id",
                "event_id",
                "KOL_name",
                "target_entity",
                "event_type",
                "anchor_date",
                "published_time",
                "post_url",
                "post_text",
            ]
            if c in df_posts_enriched.columns
        ]
        df_merged = df_comments.merge(df_posts_enriched[meta_cols].drop_duplicates("post_id"), on="post_id", how="inner")

        # 3. Tách cửa sổ [T, T+14] & sinh sample_uid cố định
        df_merged["anchor_dt"] = pd.to_datetime(df_merged["anchor_date"], format="mixed", errors="coerce")
        df_merged["post_dt"] = pd.to_datetime(df_merged["published_time"], format="mixed", errors="coerce")
        df_merged["cmt_dt"] = pd.to_datetime(df_merged["comment_time"], format="mixed", errors="coerce")

        df_merged["post_days_from_T"] = (df_merged["post_dt"].dt.floor("D") - df_merged["anchor_dt"].dt.floor("D")).dt.days
        df_merged["cmt_days_from_T"] = (df_merged["cmt_dt"].dt.floor("D") - df_merged["anchor_dt"].dt.floor("D")).dt.days

        in_window_mask = (
            df_merged["cmt_days_from_T"].notna()
            & (df_merged["cmt_days_from_T"] >= 0)
            & (df_merged["cmt_days_from_T"] <= 14)
        )

        sort_cols = [c for c in ["event_id", "post_id", "comment_time", "comment_id"] if c in df_merged.columns]
        df_T0_T14 = df_merged[in_window_mask].sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
        df_outside = df_merged[~in_window_mask].sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

        if "sample_uid" in df_T0_T14.columns:
            df_T0_T14 = df_T0_T14.drop(columns=["sample_uid"])
        df_T0_T14.insert(0, "sample_uid", [f"CMT_{i:05d}" for i in range(1, len(df_T0_T14) + 1)])

        for_anno_path = ANNOTATED_DIR / "comments_T0_T14_for_annotation.csv"
        outside_path = ANNOTATED_DIR / "comments_outside_window.csv"

        df_T0_T14.to_csv(for_anno_path, index=False, encoding="utf-8-sig")
        df_outside.to_csv(outside_path, index=False, encoding="utf-8-sig")

        print(f"[Stage 1 - Window] Trong cửa sổ [T, T+14]: {len(df_T0_T14):,} dòng | Ngoài cửa sổ: {len(df_outside):,} dòng.")
        print(f"  -> Đã lưu file chờ gán nhãn: {for_anno_path}")

        # 4. Xuất file bài đăng trong cửa sổ [T, T+14]
        valid_post_ids = set(df_T0_T14["post_id"].dropna().unique())
        df_post_T0_T14 = df_posts[df_posts["post_id"].isin(valid_post_ids)].drop(columns=["kol_key"], errors="ignore")

        post_T0_T14_path = ANNOTATED_DIR / "posts_T0_T14.csv"
        df_post_T0_T14.to_csv(post_T0_T14_path, index=False, encoding="utf-8-sig")
        print(f"  -> Đã lưu file bài đăng [T, T+14]: {post_T0_T14_path} ({len(df_post_T0_T14):,} bài)")

        return df_T0_T14, df_post_T0_T14


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy Stage 1: Làm sạch kỹ thuật & tách cửa sổ [T, T+14]")
    parser.add_argument("--posts", type=str, default="final_posts.csv")
    parser.add_argument("--events", type=str, default="33_Ground_Truth_Events.csv")
    parser.add_argument("--comments", type=str, default="final_comments_raw.csv")
    args = parser.parse_args()

    processor = Stage1WindowProcessor()
    processor.run(posts_filename=args.posts, events_filename=args.events, comments_filename=args.comments)
