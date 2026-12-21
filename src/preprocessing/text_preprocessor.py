# Chức năng: Stage 2 - Tiền xử lý văn bản tiếng Việt cho bài toán phân tích cảm xúc bình luận KOL.
# Tích hợp:
#   - Từ điển dịch Emoji sang tiếng Việt (emoji_vi_dict.csv)
#   - Mô hình chuẩn hóa teencode theo ngữ cảnh (ViSoLexNormalizer)
#   - 3 kịch bản thực nghiệm:
#       1. sc1_simple_clean  : Làm sạch cơ bản (xóa URL, NFC, rút gọn lặp ký tự/dấu câu), giữ nguyên emoji & teencode.
#       2. sc2_emoji_only    : Dịch emoji sang tiếng Việt qua emoji_vi_dict.csv, giữ nguyên teencode.
#       3. sc3_emoji_visolex : Dịch emoji sang tiếng Việt kết hợp chuẩn hóa teencode qua ViSoLexNormalizer.
#   - Phân nhánh định dạng đầu ra cho 2 nhóm kiến trúc: SVM (TF-IDF + ViTokenizer) và PhoBERT (giữ ngữ cảnh tự nhiên).

import re
import unicodedata
from pathlib import Path
import pandas as pd
import torch
from pyvi import ViTokenizer
from tqdm.auto import tqdm


class KOLTextPreprocessor:
    """Bộ tiền xử lý văn bản tiếng Việt 3 kịch bản cho bình luận mạng xã hội."""

    SCENARIOS = (
        "sc1_simple_clean",
        "sc2_emoji_only",
        "sc3_emoji_visolex",
    )
    SUPPORTED_MODELS = ("svm", "phobert")

    EMOJI_SEQ_PATTERN = re.compile(
        r"([\U0001F1E6-\U0001F1FF]{2}"
        r"|[\U0001F300-\U0001FAFF\u2600-\u27BF]"
        r"(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF\u2640\u2642\u2695\u2696\u2708])*)"
    )

    def __init__(
        self,
        kol_root: str | Path,
        emoji_dict_filename: str = "emoji_vi_dict.csv",
        use_visolex: bool = True,
        max_visolex_chars: int = 500,
    ):
        self.kol_root = Path(kol_root)
        if not self.kol_root.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục dự án: {self.kol_root}")

        self.max_visolex_chars = max_visolex_chars
        self.visolex_cache: dict[str, str] = {}
        self.visolex_normalizer = None

        # 1. Nạp từ điển Emoji tiếng Việt
        self.emoji_map = self._load_emoji_dict(emoji_dict_filename)
        self.sorted_emojis = sorted(self.emoji_map.keys(), key=len, reverse=True)

        # 2. Khởi tạo mô hình ViSoLexNormalizer (chỉ nạp khi dùng kịch bản 3)
        if use_visolex:
            self._init_visolex()

    @staticmethod
    def clean_ws_nfc(val) -> str:
        """Chuẩn hóa Unicode NFC, xóa variation selector (\uFE0E, \uFE0F) và gom khoảng trắng."""
        if val is None or pd.isna(val):
            return ""
        s = unicodedata.normalize("NFC", str(val))
        s = re.sub(r"[\uFE0E\uFE0F]", "", s)
        return " ".join(s.split()).strip()

    def _load_emoji_dict(self, filename: str) -> dict[str, str]:
        p1 = self.kol_root / filename
        if p1.exists():
            dict_path = p1
        else:
            hits = sorted(
                [p for p in self.kol_root.rglob(filename) if p.is_file()],
                key=lambda p: (-p.stat().st_mtime, p.name),
            )
            if not hits:
                raise FileNotFoundError(f"Không tìm thấy '{filename}' trong {self.kol_root}")
            dict_path = hits[0]

        df_emo = pd.read_csv(dict_path, dtype="string").fillna("")
        cols_lower = {c.lower(): c for c in df_emo.columns}
        src_col = cols_lower.get("emoji") or cols_lower.get("icon") or df_emo.columns[0]
        dst_col = (
            cols_lower.get("text_vi")
            or cols_lower.get("vi_text")
            or cols_lower.get("vi_meaning")
            or cols_lower.get("meaning")
            or cols_lower.get("label")
            or (df_emo.columns[1] if len(df_emo.columns) > 1 else df_emo.columns[0])
        )

        mapping: dict[str, str] = {}
        for _, row in df_emo.iterrows():
            k = unicodedata.normalize("NFC", str(row[src_col])).strip()
            k = re.sub(r"[\uFE0E\uFE0F]", "", k)
            v = self.clean_ws_nfc(row[dst_col])
            if k and k != "#ERROR!" and v:
                mapping[k] = v

        print(f"[Emoji Dict] Đã nạp {len(mapping):,} cặp từ từ '{dict_path.name}'.")
        return mapping

    def _init_visolex(self) -> None:
        from visonorm.lexnorm.normalize import ViSoLexNormalizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.visolex_normalizer = ViSoLexNormalizer()
        if hasattr(self.visolex_normalizer, "device"):
            self.visolex_normalizer.device = device
        print(f"[ViSoLex] Đã khởi tạo ViSoLexNormalizer trên thiết bị: {device}.")

    def _trim_sentence(self, sentence: str, max_chars: int | None = None) -> str:
        limit = max_chars or self.max_visolex_chars
        s = self.clean_ws_nfc(sentence)
        if len(s) <= limit:
            return s
        cut = s[:limit].rsplit(" ", 1)[0].strip()
        return cut if cut else s[:limit].strip()

    def _infer_visolex_safe(self, text: str) -> str:
        """Gọi ViSoLexNormalizer an toàn với cache và cơ chế cắt ngắn dự phòng tránh IndexError."""
        if self.visolex_normalizer is None:
            self._init_visolex()

        s_in = self._trim_sentence(text, self.max_visolex_chars)
        if not s_in:
            return ""
        if s_in in self.visolex_cache:
            return self.visolex_cache[s_in]

        try:
            res = self.visolex_normalizer.normalize_sentence(s_in)
            out = " ".join(map(str, res)) if isinstance(res, list) else str(res)
            out = self.clean_ws_nfc(out)
        except IndexError:
            s_short = self._trim_sentence(s_in, max_chars=240)
            try:
                res = self.visolex_normalizer.normalize_sentence(s_short)
                out = " ".join(map(str, res)) if isinstance(res, list) else str(res)
                out = self.clean_ws_nfc(out)
            except Exception:
                out = s_short
        except Exception:
            out = s_in

        self.visolex_cache[s_in] = out
        return out

    # =========================================================================
    # 3 KỊCH BẢN TIỀN XỬ LÝ CƠ SỞ (SC1 -> SC3)
    # =========================================================================
    def simple_clean(self, text: str) -> str:
        """Kịch bản 1 (sc1_simple_clean): Xóa URL, chuẩn hóa NFC, rút gọn lặp ký tự & dấu câu."""
        s = self.clean_ws_nfc(text)
        if not s:
            return ""
        s = re.sub(r"https?://\S+|www\.\S+", " ", s)
        s = re.sub(r"([a-zA-ZÀ-ỹ])\1{2,}", r"\1", s, flags=re.UNICODE)
        s = re.sub(r"([!?.,])\1{2,}", r"\1\1", s)
        return self.clean_ws_nfc(s)

    def map_emoji_keep_teencode(self, text: str) -> str:
        """Kịch bản 2 (sc2_emoji_only): Dịch emoji sang tiếng Việt qua từ điển, giữ nguyên teencode."""
        s = self.simple_clean(text)
        if not s or not self.sorted_emojis:
            return s
        for emo in self.sorted_emojis:
            if emo in s:
                s = s.replace(emo, f" {self.emoji_map[emo]} ")
        return self.clean_ws_nfc(s)

    def normalize_emoji_and_visolex(self, text: str) -> str:
        """Kịch bản 3 (sc3_emoji_visolex): Dịch emoji sang tiếng Việt kết hợp chuẩn hóa teencode ViSoLex."""
        s = self.map_emoji_keep_teencode(text)
        if not s:
            return ""
        return self._infer_visolex_safe(s)

    def run_scenario_base(self, text: str, scenario: str) -> str:
        if scenario == "sc1_simple_clean":
            return self.simple_clean(text)
        if scenario == "sc2_emoji_only":
            return self.map_emoji_keep_teencode(text)
        if scenario == "sc3_emoji_visolex":
            return self.normalize_emoji_and_visolex(text)
        raise ValueError(f"Kịch bản không hợp lệ: {scenario}. Chọn trong {self.SCENARIOS}")

    # =========================================================================
    # ĐỊNH DẠNG ĐẦU RA THEO KIẾN TRÚC MÔ HÌNH (SVM vs PHOBERT)
    # =========================================================================
    def format_for_model(self, norm_text: str, model_name: str) -> str:
        s = self.clean_ws_nfc(norm_text)
        if not s:
            return ""

        model = model_name.strip().lower()
        if model == "phobert":
            return s

        if model == "svm":
            # Tách câu thành các đoạn chữ và emoji theo đúng thứ tự gốc (không dồn emoji về cuối câu)
            segments = self.EMOJI_SEQ_PATTERN.split(s)
            formatted_parts = []
            for seg in segments:
                if not seg:
                    continue
                if self.EMOJI_SEQ_PATTERN.fullmatch(seg):
                    formatted_parts.append(seg)
                else:
                    txt = seg.lower()
                    txt = re.sub(r"[^\wÀ-ỹ\s]", " ", txt, flags=re.UNICODE)
                    txt = self.clean_ws_nfc(txt)
                    if txt:
                        formatted_parts.append(self.clean_ws_nfc(ViTokenizer.tokenize(txt)))
            return self.clean_ws_nfc(" ".join(formatted_parts))

        raise ValueError(f"Model không hỗ trợ: {model_name}. Chỉ hỗ trợ {self.SUPPORTED_MODELS}")

    # =========================================================================
    # LỌC DỮ LIỆU HỢP LỆ SAU GÁN NHÃN & XUẤT FILE THEO KỊCH BẢN
    # =========================================================================
    def prepare_labeled_dataframe(
        self,
        df_raw: pd.DataFrame,
        drop_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Xóa cột thừa, loại bỏ các dòng note == 'drop', khử trùng lặp sample_uid và lọc nhãn hợp lệ."""
        default_drop = ["gold_round", "cmt_days_from_T", "post_text", "event_id", "event_type"]
        cols_to_drop = [c for c in (drop_cols or default_drop) if c in df_raw.columns]

        df = df_raw.drop(columns=cols_to_drop).copy() if cols_to_drop else df_raw.copy()

        # Lọc bỏ các dòng đánh dấu nhiễu 'drop' ở cột note rồi xóa cột note
        if "note" in df.columns:
            note_lower = df["note"].map(self.clean_ws_nfc).str.lower()
            df = df[note_lower != "drop"].drop(columns=["note"]).reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)

        # Khử trùng lặp theo sample_uid (giữ bản sau / gold_set)
        uid_col = "sample_uid" if "sample_uid" in df.columns else df.columns[0]
        uid_norm = df[uid_col].map(self.clean_ws_nfc)
        has_uid = uid_norm != ""
        df_dedup = pd.concat(
            [
                df[has_uid].assign(_u=uid_norm[has_uid]).drop_duplicates(subset=["_u"], keep="last").drop(columns=["_u"]),
                df[~has_uid],
            ],
            ignore_index=True,
        )

        # Chỉ giữ lại các dòng có nhãn cảm xúc hợp lệ (khác rỗng và khác EXCLUDE)
        label_clean = df_dedup["label"].map(self.clean_ws_nfc)
        valid_mask = (label_clean != "") & (label_clean.str.upper() != "EXCLUDE")
        return df_dedup[valid_mask].reset_index(drop=True)

    def export_scenario(
        self,
        df_ready: pd.DataFrame,
        scenario: str,
        output_dir: str | Path | None = None,
        overwrite: bool = True,
    ) -> dict[str, Path]:
        """Chạy 1 kịch bản và xuất đồng thời 2 file CSV cho SVM và PhoBERT."""
        out_folder = Path(output_dir) if output_dir else self.kol_root
        out_folder.mkdir(parents=True, exist_ok=True)

        tqdm.pandas(desc=f"[{scenario}] Chuẩn hóa nền")
        base_series = df_ready["comment_text_clean"].progress_apply(
            lambda x: self.run_scenario_base(x, scenario)
        )

        exported_paths: dict[str, Path] = {}
        for model_name in self.SUPPORTED_MODELS:
            out_col = f"text_{model_name}"
            df_out = df_ready.copy()
            df_out["preprocess_scenario"] = pd.Series(scenario, index=df_out.index, dtype="string")
            tqdm.pandas(desc=f"[{scenario} -> {model_name.upper()}]")
            df_out[out_col] = base_series.progress_apply(lambda x: self.format_for_model(x, model_name))

            target_path = out_folder / f"{scenario}_{model_name}_{len(df_out)}.csv"
            if not overwrite and target_path.exists():
                idx = 1
                while (out_folder / f"{target_path.stem}_v{idx}{target_path.suffix}").exists():
                    idx += 1
                target_path = out_folder / f"{target_path.stem}_v{idx}{target_path.suffix}"
            df_out.to_csv(target_path, index=False, encoding="utf-8-sig")
            exported_paths[model_name] = target_path
            print(f"  -> [{model_name.upper()}] ({out_col}): {target_path.name}")
        return exported_paths