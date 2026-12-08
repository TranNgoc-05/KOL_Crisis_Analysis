# Chức năng: Pipeline tiền xử lý dữ liệu bình luận KOL (ViSoLex + emoji_vi_dict.csv)
# Hỗ trợ 2 giai đoạn:
#   - Stage 1 (Trước gán nhãn): Làm sạch kỹ thuật (lưu vào data/processed)
#                               + Ánh xạ Event & Tách cửa sổ [T, T+14] (lưu vào data/annotated)
#   - Stage 2 (Sau gán nhãn): Chuẩn hóa ViSoLex + Emoji + Phân nhánh 2 nhóm kiến trúc:
#       + Nhánh 1: Mô hình học máy truyền thống (Traditional / Statistical ML - vd: TF-IDF + SVM)
#       + Nhánh 2: Mô hình ngôn ngữ tiền huấn luyện (Pretrained Language Models - PLMs, có & không tách từ)

import re
import argparse
import unicodedata
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from pyvi import ViTokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

METADATA_DIR = DATA_DIR / "metadata"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATED_DIR = DATA_DIR / "annotated"
DICT_DIR = DATA_DIR / "dictionaries"


class KOLDataPreprocessor:
    def __init__(self, emoji_dict_path=None, use_visolex=True):
        """
        Khởi tạo bộ tiền xử lý dữ liệu KOL.
        Tham số:
            emoji_dict_path: Đường dẫn tới file emoji_vi_dict.csv.
            use_visolex: True khi chạy Stage 2 (nạp model ViSoLexNormalizer),
                         False khi chỉ chạy Stage 1 để tiết kiệm thời gian.
        """
        self.emoji_dict = {}
        self.emoji_regex = None
        self.visolex_normalizer = None
        self.visolex_cache = {}

        emoji_path = Path(emoji_dict_path) if emoji_dict_path else (DICT_DIR / "emoji_vi_dict.csv")

        # 1. Nạp từ điển Emoji tiếng Việt
        if emoji_path.exists():
            df_emoji = pd.read_csv(emoji_path, dtype=str).dropna(subset=["emoji", "vi_meaning"])
            for _, row in df_emoji.iterrows():
                em = str(row["emoji"]).strip()
                meaning = unicodedata.normalize("NFC", str(row["vi_meaning"])).strip().lower()
                if not em or em == "#ERROR!" or not meaning:
                    continue
                if all(ord(c) < 128 for c in em):
                    continue
                self.emoji_dict[em] = meaning

            if self.emoji_dict:
                sorted_emojis = sorted(self.emoji_dict.keys(), key=len, reverse=True)
                self.emoji_regex = re.compile("|".join(map(re.escape, sorted_emojis)))
            print(f"[Init] Đã nạp {len(self.emoji_dict)} emoji hợp lệ từ {emoji_path.name}.")
        else:
            print(f"[Cảnh báo] Không tìm thấy từ điển emoji tại: {emoji_path}")

        # 2. Khởi tạo mô hình chuẩn hóa ngữ cảnh ViSoLex (chỉ nạp khi chạy Stage 2 / test)
        if use_visolex:
            from visonorm import ViSoLexNormalizer
            self.visolex_normalizer = ViSoLexNormalizer()
            print("[Init] Đã khởi tạo mô hình ngữ cảnh ViSoLexNormalizer.")

    # =========================================================================
    # CÁC HÀM XỬ LÝ VĂN BẢN CẤP ĐỘ CÂU (DÙNG CHO NOTEBOOK KIỂM THỬ & PIPELINE)
    # =========================================================================
    def basic_technical_clean(self, text: str) -> str:
        """Tầng 1: Chuẩn hóa NFC, xóa URL rác, chuẩn hóa khoảng trắng (giữ tên riêng & dấu câu)."""
        if pd.isna(text) or not isinstance(text, str):
            return ""
        s = unicodedata.normalize("NFC", text)
        s = re.sub(r"https?://\S+|www\.\S+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def replace_emojis(self, text: str) -> str:
        """Thay thế emoji bằng nghĩa tiếng Việt từ emoji_vi_dict.csv."""
        if not self.emoji_regex:
            return text
        return self.emoji_regex.sub(lambda m: f" {self.emoji_dict[m.group(0)]} ", text)

    def normalize_with_visolex(self, text: str) -> str:
        """Chuẩn hóa teencode theo ngữ cảnh bằng ViSoLex (có bộ nhớ đệm cache)."""
        s = str(text).strip()
        if not s:
            return ""
        if self.visolex_normalizer is None:
            from visonorm import ViSoLexNormalizer
            self.visolex_normalizer = ViSoLexNormalizer()

        if s in self.visolex_cache:
            return self.visolex_cache[s]

        res = self.visolex_normalizer.normalize_sentence(s)
        out = " ".join(map(str, res)) if isinstance(res, list) else str(res)
        self.visolex_cache[s] = out
        return out

    def normalize_base(self, text: str) -> str:
        """Chuẩn hóa nền dùng chung: Emoji -> Ký tự lặp -> Dấu câu lặp -> ViSoLex."""
        s = self.basic_technical_clean(text)
        if not s:
            return ""
        s = self.replace_emojis(s)
        s = re.sub(r"([a-zA-ZÀ-ỹ])\1{2,}", r"\1", s)
        s = re.sub(r"([!?.,])\1{2,}", r"\1\1", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = self.normalize_with_visolex(s)
        return re.sub(r"\s+", " ", s).strip()

    def process(self, text: str, target_model: str = "svm", pre_normalized_base: str = None) -> str:
        """
        Hàm phân nhánh tiền xử lý theo 2 nhóm kiến trúc mô hình:
        - Nhánh mô hình học máy truyền thống ('svm'):
            Hạ chữ thường, loại bỏ dấu câu, tách từ ghép ViTokenizer (tối ưu cho TF-IDF).
        - Nhánh mô hình ngôn ngữ tiền huấn luyện - PLMs ('phobert', 'cafebert'):
            Giữ nguyên chữ hoa & dấu câu biểu cảm để bảo toàn ngữ cảnh:
              + 'phobert'  : Có tách từ ghép ViTokenizer ('_') cho các PLM yêu cầu word-level.
        """
        base = pre_normalized_base if pre_normalized_base is not None else self.normalize_base(text)
        if not base:
            return ""

        if target_model == "svm":
            s = base.lower()
            s = re.sub(r"[^\wÀ-ỹ\s]", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            return re.sub(r"\s+", " ", ViTokenizer.tokenize(s)).strip()

        elif target_model == "phobert":
            return re.sub(r"\s+", " ", ViTokenizer.tokenize(base)).strip()

        elif target_model == "cafebert":
            return base

        else:
            raise ValueError(f"target_model không hợp lệ: {target_model}. Chọn 'svm', 'phobert' hoặc 'cafebert'.")

    # =========================================================================
    # STAGE 1: LÀM SẠCH KỸ THUẬT & TÁCH CỬA SỔ [T, T+14] (CHẠY TRƯỚC GÁN NHÃN)
    # =========================================================================
    def run_stage1_windowing(self):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

        posts_path = METADATA_DIR / "final_posts.csv"
        events_path = METADATA_DIR / "36_Ground_Truth_Events.csv"
        comments_path = RAW_DIR / "final_comments.csv"

        df_posts = pd.read_csv(posts_path, dtype=str)
        df_comments = pd.read_csv(comments_path, dtype=str)
        df_events = pd.read_csv(events_path, dtype=str)

        df_posts["post_id"] = df_posts["post_id"].str.strip()
        df_comments["post_id"] = df_comments["post_id"].str.strip()

        # 1. Làm sạch kỹ thuật & lưu vào data/processed/
        df_comments["comment_text_raw"] = df_comments["comment_text"]
        df_comments["comment_text_clean"] = df_comments["comment_text_raw"].apply(self.basic_technical_clean)

        empty_mask = df_comments["comment_text_clean"] == ""
        dup_mask = (~empty_mask) & df_comments.duplicated(subset=["post_id", "comment_text_clean"], keep="first")
        remove_mask = empty_mask | dup_mask

        df_removed = df_comments[remove_mask].copy()
        removed_log_path = PROCESSED_DIR / "final_comments_removed_log.csv"
        if not df_removed.empty:
            df_removed["ly_do_xoa"] = "Trùng lặp (post_id, nội dung)"
            df_removed.loc[empty_mask[remove_mask], "ly_do_xoa"] = "Rỗng hoặc chỉ chứa URL"
            df_removed.to_csv(removed_log_path, index=False, encoding="utf-8-sig")

        df_comments = df_comments[~remove_mask].reset_index(drop=True)
        cleaned_path = PROCESSED_DIR / "final_comments_cleaned.csv"
        df_comments.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

        print(f"[Stage 1 - Clean] Còn {len(df_comments)} bình luận sạch (đã xóa {int(remove_mask.sum())} dòng).")
        print(f"  -> Đã lưu: {cleaned_path}")
        if not df_removed.empty:
            print(f"  -> Đã lưu: {removed_log_path}")

        # 2. Ánh xạ KOL - Event - Post - Comment
        def norm_kol_key(s):
            s = re.sub(r"\s+", " ", str(s)).strip().lower()
            return re.sub(r"\s*\(.*?\)", "", s).strip()

        df_events["kol_key"] = df_events["KOL_name"].apply(norm_kol_key)
        df_events_renamed = df_events.rename(columns={
            "ID Sự kiện (event_id)": "event_id",
            "Phân loại sự kiện (event_type)": "event_type",
            "Cột mốc T (anchor_date)": "anchor_date",
        })

        df_posts["kol_key"] = df_posts["target_entity"].apply(norm_kol_key)
        df_posts_enriched = df_posts.merge(
            df_events_renamed[["kol_key", "event_id", "KOL_name", "event_type", "anchor_date"]].drop_duplicates("kol_key"),
            on="kol_key",
            how="left",
        )

        unmatched_kols = df_posts_enriched[df_posts_enriched["event_id"].isna()]["target_entity"].unique()
        if len(unmatched_kols) > 0:
            print(f"[Cảnh báo] target_entity chưa khớp với 36_Ground_Truth_Events.csv: {unmatched_kols}")

        meta_cols = ["post_id", "event_id", "KOL_name", "target_entity", "event_type", "anchor_date", "published_time", "post_text"]
        df_merged = df_comments.merge(df_posts_enriched[meta_cols].drop_duplicates("post_id"), on="post_id", how="inner")

        # 3. Tách cửa sổ [T, T+14] & lưu file phục vụ gán nhãn vào data/annotated/
        df_merged["anchor_dt"] = pd.to_datetime(df_merged["anchor_date"], errors="coerce")
        df_merged["post_dt"] = pd.to_datetime(df_merged["published_time"], errors="coerce")
        df_merged["cmt_dt"] = pd.to_datetime(df_merged["comment_time"], errors="coerce")

        df_merged["post_days_from_T"] = (df_merged["post_dt"].dt.floor("D") - df_merged["anchor_dt"].dt.floor("D")).dt.days
        df_merged["cmt_days_from_T"] = (df_merged["cmt_dt"].dt.floor("D") - df_merged["anchor_dt"].dt.floor("D")).dt.days

        in_window_mask = df_merged["cmt_days_from_T"].notna() & (df_merged["cmt_days_from_T"] >= 0) & (df_merged["cmt_days_from_T"] <= 14)

        df_T0_T14 = df_merged[in_window_mask].sort_values(by=["event_id", "post_id", "comment_time"]).reset_index(drop=True)
        df_outside = df_merged[~in_window_mask].sort_values(by=["event_id", "post_id", "comment_time"]).reset_index(drop=True)

        for_anno_path = ANNOTATED_DIR / "comments_T0_T14_for_annotation.csv"
        outside_path = ANNOTATED_DIR / "comments_outside_window.csv"

        df_T0_T14.to_csv(for_anno_path, index=False, encoding="utf-8-sig")
        df_outside.to_csv(outside_path, index=False, encoding="utf-8-sig")

        print(f"[Stage 1 - Window] Trong cửa sổ [T, T+14]: {len(df_T0_T14)} dòng | Ngoài cửa sổ: {len(df_outside)} dòng.")
        print(f"  -> Đã lưu file chờ gán nhãn: {for_anno_path}")

    # =========================================================================
    # STAGE 2: CHUẨN HÓA VISOLEX & XUẤT FILE CHO MÔ HÌNH (CHẠY SAU GÁN NHÃN)
    # =========================================================================
    def run_stage2_model_prep(self, annotated_filename="stance_dataset.csv", label_col="final_label"):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        annotated_path = ANNOTATED_DIR / annotated_filename

        if not annotated_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file đã gán nhãn tại: {annotated_path}")

        df = pd.read_csv(annotated_path, dtype=str)

        if label_col in df.columns:
            before_cnt = len(df)
            df = df[df[label_col].notna() & (df[label_col].str.strip().str.upper() != "EXCLUDE")].reset_index(drop=True)
            print(f"[Stage 2 - Filter] Giữ lại {len(df)}/{before_cnt} dòng hợp lệ (đã lọc EXCLUDE/rỗng).")

        tqdm.pandas(desc="Chuẩn hóa ViSoLex + Emoji")
        base_series = df["comment_text_clean"].progress_apply(self.normalize_base)

        for model_name in ["svm", "phobert"]:
            df_out = df.copy()
            df_out[f"text_{model_name}"] = [
                self.process("", target_model=model_name, pre_normalized_base=b) for b in base_series
            ]
            out_file = PROCESSED_DIR / f"data_preprocessed_{model_name}.csv"
            df_out.to_csv(out_file, index=False, encoding="utf-8-sig")
            print(f"  -> Đã xuất: {out_file} ({len(df_out)} dòng)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy pipeline tiền xử lý dữ liệu KOL")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True, help="1: Trước gán nhãn | 2: Sau gán nhãn")
    parser.add_argument("--anno-file", type=str, default="stance_dataset.csv", help="Tên file đã chốt nhãn trong data/annotated/")
    args = parser.parse_args()

    if args.stage == 1:
        preprocessor = KOLDataPreprocessor(use_visolex=False)
        preprocessor.run_stage1_windowing()
    elif args.stage == 2:
        preprocessor = KOLDataPreprocessor(use_visolex=True)
        preprocessor.run_stage2_model_prep(annotated_filename=args.anno_file, label_col="final_label")