import base64
import csv
import json
import os
import random
import re
import time
import os
from datetime import timedelta, datetime
from urllib.parse import parse_qs, urlparse
from pathlib import Path
from playwright.sync_api import sync_playwright

# ================= CẤU HÌNH =================
# Thư mục gốc: facebook-scraper
BASE_DIR = Path(__file__).resolve().parents[2]

LINKS_DIR = BASE_DIR / "data" / "metadata"
RAW_DIR = BASE_DIR / "data" / "raw"

# Thư mục lưu dữ liệu
POSTS_DIR = LINKS_DIR
COMMENTS_DIR = RAW_DIR

# Tự động tạo thư mục nếu chưa có
POSTS_DIR.mkdir(parents=True, exist_ok=True)
COMMENTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = str(LINKS_DIR / "final_links.csv")
OUTPUT_POSTS_CSV = str(POSTS_DIR / "final_posts.csv")
OUTPUT_COMMENTS_CSV = str(COMMENTS_DIR / "final_comments.csv")
CHECKPOINT_FILE = str(LINKS_DIR / "checkpoint.json")
BROWSER_PROFILE_DIR = str(BASE_DIR / "fb_browser_profile")

# Số vòng bấm "Xem thêm bình luận" tối đa cho mỗi bài viết
MAX_COMMENT_LOAD_ROUNDS = 20

# Thời gian nghỉ ngẫu nhiên giữa các bài viết (giây)
POST_SLEEP_MIN = 4.0
POST_SLEEP_MAX = 7.0
# ============================================

POST_FIELDS = [
    "post_id",
    "post_url",
    "input_author_name",
    "target_entity",
    "target_input",
    "post_type",
    "author_name",
    "author_id",
    "author_url",
    "published_time",
    "text",
    "post_text",
    "shared_text",
    "total_reactions",
    "total_comments",
    "total_shares",
    "react_like",
    "react_love",
    "react_care",
    "react_haha",
    "react_wow",
    "react_sad",
    "react_angry",
]

COMMENT_FIELDS = [
    "post_id",
    "comment_id",
    "comment_level",      # 'root' hoặc 'reply'
    "parent_comment_id",  # trống nếu là root; chứa comment_id gốc nếu là reply
    "reply_to_name",      # tên tài khoản được reply (tách từ đầu câu nếu có)
    "reply_count",        # tổng số reply của comment gốc (0 nếu là reply)
    "commenter_name",
    "commenter_id",
    "commenter_url",
    "comment_time",
    "comment_text",
    "cmt_total_reactions",
    "cmt_react_like",
    "cmt_react_love",
    "cmt_react_care",
    "cmt_react_haha",
    "cmt_react_wow",
    "cmt_react_sad",
    "cmt_react_angry",
]

REACTION_ID_MAP = {
    "1635855486666999": "like",
    "1678524932434102": "love",
    "613557422527858": "care",
    "115940658764963": "haha",
    "478547315650144": "wow",
    "908563459236466": "sad",
    "444813342392137": "angry",
}


# ---------------- CHECKPOINT ----------------
def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    "completed_targets": set(data.get("completed_targets", [])),
                    "scraped_post_ids": set(data.get("scraped_post_ids", [])),
                }
        except Exception as e:
            print(f"[CẢNH BÁO] Lỗi đọc {CHECKPOINT_FILE}, tạo mới: {e}")
    return {"completed_targets": set(), "scraped_post_ids": set()}


def save_checkpoint(state: dict):
    payload = {
        "completed_targets": list(state["completed_targets"]),
        "scraped_post_ids": list(state["scraped_post_ids"]),
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = CHECKPOINT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CHECKPOINT_FILE)


# ---------------- ĐỆ QUY BÓC TÁCH JSON GRAPHQL ----------------
def walk_json(obj, skip_keys=None):
    if skip_keys is None:
        skip_keys = set()
    if isinstance(obj, dict):
        yield obj
        for k, v in obj.items():
            if k in skip_keys:
                continue
            yield from walk_json(v, skip_keys)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk_json(item, skip_keys)


def decode_fb_id(raw_id) -> str:
    if not raw_id:
        return ""
    s = str(raw_id).strip()
    if s.isdigit():
        return s
    if len(s) > 10:
        try:
            padded = s + "=" * ((4 - len(s) % 4) % 4)
            decoded = base64.b64decode(padded).decode("utf-8", errors="ignore")
            nums = re.findall(r"(\d{10,})", decoded)
            if nums:
                return nums[-1]
        except Exception:
            pass
    return s if s.isdigit() else ""


def parse_vn_or_en_number(val) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if not isinstance(val, str):
        return None
    s = val.strip().lower().replace("\xa0", " ")
    if not s:
        return None
    m = re.search(r"([\d.,]+)\s*(k|nghìn|m|triệu)?", s)
    if not m:
        return None
    num_str, suffix = m.group(1), m.group(2)
    if suffix in ("k", "nghìn"):
        return int(float(num_str.replace(",", ".")) * 1000)
    if suffix in ("m", "triệu"):
        return int(float(num_str.replace(",", ".")) * 1_000_000)
    digits = re.sub(r"[^\d]", "", num_str)
    return int(digits) if digits else None


def resolve_post_id(node: dict, feedback: dict) -> str:
    for key in ["post_id", "legacy_fbid", "subscription_target_id", "video_id"]:
        val = node.get(key) or feedback.get(key)
        if val and str(val).isdigit():
            return str(val)

    for sub_key in ["creation_story", "video", "short_form_video_context"]:
        sub_obj = node.get(sub_key)
        if isinstance(sub_obj, dict):
            for k in ["post_id", "legacy_fbid", "id"]:
                val = decode_fb_id(sub_obj.get(k))
                if val.isdigit():
                    return val

    post_url = node.get("wwwURL") or node.get("url") or ""
    for pat in [r"/posts/(\d+)", r"/videos/(\d+)", r"/reel/(\d+)", r"story_fbid=(\d+)", r"fbid=(\d+)", r"v=(\d+)"]:
        m = re.search(pat, post_url)
        if m:
            return m.group(1)

    return decode_fb_id(node.get("id"))


def parse_reactions_safe(container: dict, is_post: bool = False) -> dict:
    breakdown = {
        "like": 0,
        "love": 0,
        "care": 0,
        "haha": 0,
        "wow": 0,
        "sad": 0,
        "angry": 0,
    }
    has_detail = False
    total = None

    skip = (
        {
            "replies_connection",
            "comment_list_renderer",
            "display_comments",
            "comments",
            "attached_story",
            "relevant_comments",
            "top_level_comments",
            "comment_rendering_instance",
        }
        if is_post
        else {"replies_connection", "subcomments"}
    )

    for sub in walk_json(container, skip_keys=skip):
        if not isinstance(sub, dict):
            continue
        if not is_post and sub is not container and sub.get("__typename") == "Comment":
            continue

        if isinstance(sub.get("reaction_count"), dict) and isinstance(sub["reaction_count"].get("count"), int):
            val = sub["reaction_count"]["count"]
            total = max(total, val) if total is not None else val
        elif isinstance(sub.get("reactors"), dict) and isinstance(sub["reactors"].get("count"), int):
            val = sub["reactors"]["count"]
            total = max(total, val) if total is not None else val
        elif isinstance(sub.get("i18n_reaction_count"), (int, str)):
            parsed = parse_vn_or_en_number(sub["i18n_reaction_count"])
            if parsed is not None:
                total = max(total, parsed) if total is not None else parsed
        elif isinstance(sub.get("likers"), dict) and isinstance(sub["likers"].get("count"), int):
            val = sub["likers"]["count"]
            total = max(total, val) if total is not None else val
        elif isinstance(sub.get("unified_reactors"), dict) and isinstance(sub["unified_reactors"].get("count"), int):
            val = sub["unified_reactors"]["count"]
            total = max(total, val) if total is not None else val

        top_reacts = sub.get("top_reactions")
        if isinstance(top_reacts, dict) and isinstance(top_reacts.get("edges"), list):
            for edge in top_reacts["edges"]:
                node = edge.get("node") or {}
                r_name = (node.get("reaction_type") or node.get("name") or "").lower()
                r_id = str(node.get("id") or "")
                if r_id in REACTION_ID_MAP:
                    r_name = REACTION_ID_MAP[r_id]
                if r_name in breakdown:
                    cnt = edge.get("reaction_count")
                    if cnt is None and edge.get("i18n_reaction_count") is not None:
                        cnt = parse_vn_or_en_number(edge.get("i18n_reaction_count"))
                    if isinstance(cnt, int) and cnt >= breakdown[r_name]:
                        breakdown[r_name] = cnt
                        has_detail = True

        if isinstance(sub.get("reactors_by_reaction_type"), list):
            for item in sub["reactors_by_reaction_type"]:
                r_name = (item.get("reaction_type") or "").lower()
                if r_name in breakdown and isinstance(item.get("count"), int):
                    breakdown[r_name] = max(breakdown[r_name], item["count"])
                    has_detail = True

    if has_detail:
        detail_sum = sum(breakdown.values())
        if total is None or detail_sum > total:
            total = detail_sum

    return {
        "total": total if total is not None else "",
        "detail": breakdown if has_detail else None,
    }


def parse_counts_deep(container: dict) -> tuple:
    total_comments = None
    total_shares = None

    skip = {
        "replies_connection",
        "display_comments",
        "attached_story",
        "relevant_comments",
        "top_level_comments",
    }
    for sub in walk_json(container, skip_keys=skip):
        if not isinstance(sub, dict):
            continue
        if total_comments is None:
            cri = sub.get("comment_rendering_instance")
            if isinstance(cri, dict) and isinstance((cri.get("comments") or {}).get("total_count"), int):
                total_comments = cri["comments"]["total_count"]
            elif isinstance(sub.get("total_comment_count"), int):
                total_comments = sub["total_comment_count"]
            elif isinstance(sub.get("comments"), dict) and isinstance(sub["comments"].get("total_count"), int):
                total_comments = sub["comments"]["total_count"]

        if total_shares is None:
            sc = sub.get("share_count")
            if isinstance(sc, dict) and isinstance(sc.get("count"), int):
                total_shares = sc["count"]
            elif isinstance(sub.get("i18n_share_count"), (int, str)):
                parsed = parse_vn_or_en_number(sub["i18n_share_count"])
                if parsed is not None:
                    total_shares = parsed
            elif isinstance(sub.get("reshares"), dict) and isinstance(sub["reshares"].get("count"), int):
                total_shares = sub["reshares"]["count"]

        if total_comments is not None and total_shares is not None:
            break

    return total_comments, total_shares


def extract_clean_comment_text_and_mention(body: dict) -> tuple:
    if not isinstance(body, dict):
        return "", ""
    raw_text = body.get("text")
    if raw_text is None:
        return None, ""

    ranges = body.get("ranges") or []
    reply_to_name = ""
    clean_text = raw_text

    leading_ranges = [r for r in ranges if isinstance(r, dict) and r.get("offset") == 0 and r.get("length", 0) > 0]
    if leading_ranges:
        first_r = leading_ranges[0]
        length = first_r["length"]
        entity = first_r.get("entity") or {}
        ent_type = entity.get("__typename", "")
        if (ent_type in ("User", "Page", "Group", "Actor", "")) and ("url" in entity or "id" in entity):
            reply_to_name = raw_text[:length].strip()
            clean_text = raw_text[length:].lstrip(" \t\n\r:,-")

    return clean_text, reply_to_name


def decode_all_fb_ids(raw_id) -> list:
    """Giải mã toàn bộ chuỗi số >= 10 chữ số nằm trong ID Base64 (vd: feedback:postID_commentID)."""
    if not raw_id:
        return []
    s = str(raw_id).strip()
    if s.isdigit():
        return [s]
    if len(s) > 10:
        try:
            padded = s + "=" * ((4 - len(s) % 4) % 4)
            decoded = base64.b64decode(padded).decode("utf-8", errors="ignore")
            return re.findall(r"(\d{10,})", decoded)
        except Exception:
            pass
    return []


def detect_parent_comment_id(node: dict, post_id: str = "", self_cmt_id: str = "") -> str:
    for key in ["parent_comment", "in_reply_to_comment", "parent_feedback"]:
        obj = node.get(key)
        if isinstance(obj, dict):
            pid = decode_fb_id(obj.get("legacy_fbid") or obj.get("id") or obj.get("subscription_target_id"))
            if pid and pid != self_cmt_id and pid != post_id:
                return pid

    fb = node.get("feedback") or {}
    for sub in walk_json(fb, skip_keys={"replies_connection", "subcomments"}):
        if not isinstance(sub, dict):
            continue
        for pkey in ["parent_comment_id", "in_reply_to_comment_id", "parent_feedback_id"]:
            if sub.get(pkey):
                pid = decode_fb_id(sub[pkey])
                if pid and pid != self_cmt_id and pid != post_id:
                    return pid

    # Giải mã Base64 của feedback.id (thường có dạng feedback:postId_parentCommentId)
    fb_ids = decode_all_fb_ids(fb.get("id"))
    for candidate in fb_ids:
        if candidate != post_id and candidate != self_cmt_id:
            return candidate

    return ""


def parse_comment_node(node: dict, post_id: str, level: str = "root", parent_id: str = "") -> list:
    results = []
    if not isinstance(node, dict):
        return results

    cmt_id = decode_fb_id(node.get("legacy_fbid") or node.get("id"))
    body = node.get("body") or {}
    raw_text = body.get("text") if isinstance(body, dict) else None
    clean_text, mentioned_name = extract_clean_comment_text_and_mention(body)
    if not cmt_id or clean_text is None:
        return results

    if not parent_id:
        detected_parent = detect_parent_comment_id(node, post_id=post_id, self_cmt_id=cmt_id)
        if detected_parent:
            level = "reply"
            parent_id = detected_parent

    if level == "root" and (node.get("depth") or 0) >= 1:
        level = "reply"

    # Nếu thực sự là reply thì tách reply_to_name; nếu là root (người dùng tự tag bạn bè đầu câu) thì giữ nguyên raw_text
    if level == "reply":
        final_text = clean_text
        final_reply_to = mentioned_name
    else:
        final_text = raw_text if raw_text is not None else clean_text
        final_reply_to = ""
        parent_id = ""

    author = node.get("author") or {}
    author_name = author.get("name") or ""
    author_id = str(author.get("id") or "")
    author_url = author.get("url") or (f"https://www.facebook.com/{author_id}" if author_id else "")

    created_ts = node.get("created_time")
    cmt_time = (
        datetime.fromtimestamp(created_ts).strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(created_ts, (int, float))
        else ""
    )

    react_info = parse_reactions_safe(node, is_post=False)
    detail = react_info["detail"] or {}

    replies_edges = []
    total_replies_count = None
    for sub in walk_json(node.get("feedback") or {}):
        if not isinstance(sub, dict):
            continue
        for rc_key in ["replies_connection", "subcomments", "comment_list_renderer"]:
            rc = sub.get(rc_key)
            if isinstance(rc, dict):
                if rc.get("edges"):
                    replies_edges = rc["edges"]
                if isinstance(rc.get("count"), int):
                    total_replies_count = max(total_replies_count or 0, rc["count"])
                if isinstance(rc.get("total_count"), int):
                    total_replies_count = max(total_replies_count or 0, rc["total_count"])
        if isinstance(sub.get("total_replies"), int):
            total_replies_count = max(total_replies_count or 0, sub["total_replies"])

    if total_replies_count is None:
        total_replies_count = len(replies_edges)

    results.append({
        "post_id": post_id,
        "comment_id": cmt_id,
        "comment_level": level,
        "parent_comment_id": parent_id,
        "reply_to_name": final_reply_to,
        "reply_count": total_replies_count if level == "root" else 0,
        "commenter_name": author_name,
        "commenter_id": author_id,
        "commenter_url": author_url,
        "comment_time": cmt_time,
        "comment_text": final_text,
        "cmt_total_reactions": react_info["total"],
        "cmt_react_like": detail.get("like", "") if react_info["detail"] else "",
        "cmt_react_love": detail.get("love", "") if react_info["detail"] else "",
        "cmt_react_care": detail.get("care", "") if react_info["detail"] else "",
        "cmt_react_haha": detail.get("haha", "") if react_info["detail"] else "",
        "cmt_react_wow": detail.get("wow", "") if react_info["detail"] else "",
        "cmt_react_sad": detail.get("sad", "") if react_info["detail"] else "",
        "cmt_react_angry": detail.get("angry", "") if react_info["detail"] else "",
    })

    for rep_edge in replies_edges:
        rep_node = rep_edge.get("node") or {}
        results.extend(parse_comment_node(rep_node, post_id, level="reply", parent_id=cmt_id))

    return results


def find_story_timestamp(node: dict):
    for key in ["creation_time", "publish_time", "created_time"]:
        if isinstance(node.get(key), (int, float)) and node[key] > 1000000000:
            return datetime.fromtimestamp(node[key])

    skip = {"attached_story", "substories", "display_comments", "replies_connection", "comments"}
    for sub in walk_json(node, skip_keys=skip):
        if not isinstance(sub, dict):
            continue
        if sub.get("__typename") == "Comment":
            continue
        for key in ["creation_time", "publish_time"]:
            if isinstance(sub.get(key), (int, float)) and sub[key] > 1000000000:
                return datetime.fromtimestamp(sub[key])
    return None


def merge_comment_row(comments_store: dict, pid: str, new_row: dict):
    key = (pid, new_row["comment_id"])
    old = comments_store.get(key)
    if not old:
        comments_store[key] = new_row
        return

    if new_row["comment_level"] == "reply" and old["comment_level"] == "root":
        old["comment_level"] = "reply"
        old["reply_count"] = 0
    if new_row["parent_comment_id"] and not old.get("parent_comment_id"):
        old["parent_comment_id"] = new_row["parent_comment_id"]
    if new_row["reply_to_name"] and not old.get("reply_to_name"):
        old["reply_to_name"] = new_row["reply_to_name"]
        old["comment_text"] = new_row["comment_text"]
    if new_row["reply_count"] > (old.get("reply_count") or 0):
        old["reply_count"] = new_row["reply_count"]
    if new_row["cmt_total_reactions"] != "" and old.get("cmt_total_reactions") == "":
        old["cmt_total_reactions"] = new_row["cmt_total_reactions"]
    for icon_col in [
        "cmt_react_like", "cmt_react_love", "cmt_react_care",
        "cmt_react_haha", "cmt_react_wow", "cmt_react_sad", "cmt_react_angry",
    ]:
        if new_row[icon_col] != "" and old.get(icon_col) == "":
            old[icon_col] = new_row[icon_col]


def upsert_post_store(posts_store: dict, pid: str, candidate: dict):
    existing = posts_store.get(pid, {})
    merged_detail = existing.get("react_detail")
    if candidate.get("react_detail"):
        if not merged_detail:
            merged_detail = candidate["react_detail"]
        else:
            for k, v in candidate["react_detail"].items():
                merged_detail[k] = max(merged_detail.get(k, 0), v)

    final_total_reacts = (
        candidate["total_reactions"]
        if candidate.get("total_reactions", "") != ""
        else existing.get("total_reactions", "")
    )
    if merged_detail:
        detail_sum = sum(merged_detail.values())
        if final_total_reacts == "" or detail_sum > int(final_total_reacts):
            final_total_reacts = detail_sum

    best_url = candidate.get("post_url") or existing.get("post_url") or f"https://www.facebook.com/{pid}"
    if existing.get("post_url") and "/reel/" in existing["post_url"]:
        best_url = existing["post_url"]

    posts_store[pid] = {
        "post_id": pid,
        "post_url": best_url,
        "post_type": candidate.get("post_type") or existing.get("post_type", "post"),
        "author_name": candidate.get("author_name") or existing.get("author_name", ""),
        "author_id": candidate.get("author_id") or existing.get("author_id", ""),
        "author_url": candidate.get("author_url") or existing.get("author_url", ""),
        "published_dt": candidate.get("published_dt") or existing.get("published_dt"),
        "text": candidate.get("text") or existing.get("text", ""),
        "post_text": candidate.get("post_text") or existing.get("post_text", ""),
        "shared_text": candidate.get("shared_text") or existing.get("shared_text", ""),
        "total_reactions": final_total_reacts,
        "total_comments": (
            candidate["total_comments"]
            if candidate.get("total_comments") is not None
            else existing.get("total_comments", "")
        ),
        "total_shares": (
            candidate["total_shares"]
            if candidate.get("total_shares") is not None
            else existing.get("total_shares", "")
        ),
        "react_detail": merged_detail,
    }


def extract_comment_target_ids(node: dict) -> set:
    """Lấy tập ID bài viết/story/feedback mà bình luận này trực thuộc."""
    ids = set()
    fb = node.get("feedback") or {}
    sub_pid = str(fb.get("subscription_target_id") or "")
    if sub_pid.isdigit():
        ids.add(sub_pid)

    # Giải mã feedback.id của comment (thường có dạng feedback:storyId_commentId)
    for num in decode_all_fb_ids(fb.get("id")):
        ids.add(num)

    # Giải mã id của chính comment (thường có dạng comment:storyId_commentId)
    for num in decode_all_fb_ids(node.get("id")):
        ids.add(num)

    return ids


def _iter_attachment_media_objs(node: dict):
    """Duyệt qua mọi cấu trúc media/target lồng trong attachments của Story hoặc Reel."""
    for att in node.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        for candidate in [
            att.get("media"),
            att.get("target"),
            ((att.get("styles") or {}).get("attachment") or {}).get("media"),
            ((att.get("styles") or {}).get("attachment") or {}).get("target"),
        ]:
            if isinstance(candidate, dict):
                yield candidate


def node_matches_target_ids(node: dict, feedback: dict, valid_ids: set) -> bool:
    """Kiểm tra node Story/Video/Reel/Photo có khớp với tập ID hợp lệ của bài đang mở không."""
    if not valid_ids:
        return True

    pid = resolve_post_id(node, feedback)
    if pid and pid in valid_ids:
        return True

    for key in ["id", "legacy_fbid", "post_id", "video_id", "subscription_target_id"]:
        for num in decode_all_fb_ids(node.get(key)):
            if num in valid_ids:
                return True
        for num in decode_all_fb_ids(feedback.get(key)):
            if num in valid_ids:
                return True

    for sub_key in ["creation_story", "video", "short_form_video_context", "playback_video"]:
        sub_obj = node.get(sub_key)
        if isinstance(sub_obj, dict):
            for k in ["id", "legacy_fbid", "post_id", "video_id"]:
                for num in decode_all_fb_ids(sub_obj.get(k)):
                    if num in valid_ids:
                        return True
            pv = sub_obj.get("playback_video")
            if isinstance(pv, dict):
                for num in decode_all_fb_ids(pv.get("id")):
                    if num in valid_ids:
                        return True

    for media_obj in _iter_attachment_media_objs(node):
        for k in ["id", "legacy_fbid", "post_id"]:
            for num in decode_all_fb_ids(media_obj.get(k)):
                if num in valid_ids:
                    return True

    return False


def register_related_ids_from_node(node: dict, feedback: dict, valid_ids: set):
    """Khi tìm thấy đúng node của bài/reel/ảnh đang mở, nạp thêm các ID liên quan (story_id, feedback_id) vào valid_ids."""
    pid = resolve_post_id(node, feedback)
    if pid and pid.isdigit():
        valid_ids.add(pid)
    for key in ["id", "legacy_fbid", "post_id", "video_id", "subscription_target_id"]:
        for num in decode_all_fb_ids(node.get(key)):
            valid_ids.add(num)
        for num in decode_all_fb_ids(feedback.get(key)):
            valid_ids.add(num)
    for sub_key in ["creation_story", "video", "short_form_video_context"]:
        sub_obj = node.get(sub_key)
        if isinstance(sub_obj, dict):
            for k in ["id", "legacy_fbid", "post_id", "video_id"]:
                for num in decode_all_fb_ids(sub_obj.get(k)):
                    valid_ids.add(num)
    for media_obj in _iter_attachment_media_objs(node):
        for k in ["id", "legacy_fbid", "post_id"]:
            for num in decode_all_fb_ids(media_obj.get(k)):
                valid_ids.add(num)


def extract_stories_and_comments_from_payload(
    payload_data,
    posts_store: dict,
    comments_store: dict,
    primary_post_id: str,
    valid_ids: set,
    excluded_ids: set,
    known_comment_ids: set,
    is_reel_mode: bool = False,
):
    # Bước 1: Quét Story / Video / Reel / Photo để nhận diện ID khớp và ghi nhận ID của video gợi ý (nếu là Reel)
    valid_typenames = {"Story", "Video", "Reel", "ShortFormVideo", "CreationStory", "Photo"}
    matched_story_nodes = []

    for node in walk_json(payload_data):
        if not isinstance(node, dict):
            continue
        typename = node.get("__typename")
        if typename not in valid_typenames:
            continue

        feedback = node.get("feedback") or {}
        raw_pid = resolve_post_id(node, feedback)
        if raw_pid and raw_pid in known_comment_ids:
            continue

        if node_matches_target_ids(node, feedback, valid_ids):
            register_related_ids_from_node(node, feedback, valid_ids)
            matched_story_nodes.append((node, typename, feedback, raw_pid))
        elif is_reel_mode and typename in ("Video", "Reel", "ShortFormVideo"):
            # Ghi nhận ID của các Reel gợi ý nằm trong hàng đợi để lọc bỏ bình luận của chúng ở Bước 2
            if raw_pid and raw_pid not in valid_ids:
                excluded_ids.add(raw_pid)
            for key in ["id", "legacy_fbid", "post_id", "video_id", "subscription_target_id"]:
                for num in decode_all_fb_ids(node.get(key)):
                    if num not in valid_ids:
                        excluded_ids.add(num)
                for num in decode_all_fb_ids(feedback.get(key)):
                    if num not in valid_ids:
                        excluded_ids.add(num)

    # Bước 2: Chỉ nhận các Comment có thể xác minh thuộc bài đăng hiện tại
    store_pid = primary_post_id or (next(iter(valid_ids)) if valid_ids else "")

    for node in walk_json(payload_data):
        if not isinstance(node, dict):
            continue

        if node.get("__typename") != "Comment":
            continue

        cmt_id = decode_fb_id(
            node.get("legacy_fbid") or node.get("id")
        )
        if not cmt_id:
            continue

        cmt_target_ids = extract_comment_target_ids(node) - {cmt_id}

        # Không có thông tin xác định quan hệ với bài đăng:
        # bỏ qua, không tự động gắn vào bài hiện tại.
        if not cmt_target_ids:
            continue

        # Chấp nhận nếu:
        # 1. ID đích khớp với ID hợp lệ của bài đang cào; hoặc
        # 2. ID đích là ID của một bình luận đã xác nhận thuộc bài này
        belongs_to_target = (
            bool(cmt_target_ids & valid_ids)
            or bool(cmt_target_ids & known_comment_ids)
        )
        if not belongs_to_target:
            continue
        if not store_pid:
            continue
        for c_row in parse_comment_node(node,store_pid,level="root"):
            known_comment_ids.add(c_row["comment_id"])
            merge_comment_row(
                comments_store,
                store_pid,
                c_row
            )

    # Bước 3: Trích xuất metadata, reactions, comments, shares từ các node Story/Video/Reel/Photo đã khớp
    for node, typename, feedback, raw_pid in matched_story_nodes:
        pid = primary_post_id or raw_pid
        if not pid:
            continue

        post_text = ""
        sfv = node.get("short_form_video_context") or {}
        for candidate in [
            node.get("message"),
            node.get("description"),
            node.get("title"),
            (node.get("creation_story") or {}).get("message"),
            (sfv.get("creation_story") or {}).get("message"),
        ]:
            if isinstance(candidate, dict) and candidate.get("text"):
                post_text = candidate["text"]
                break
            elif isinstance(candidate, str) and candidate.strip() and typename != "Photo":
                post_text = candidate.strip()
                break

        if not post_text:
            for sub in walk_json(node.get("comet_sections") or {}, skip_keys={"attached_story", "display_comments"}):
                if isinstance(sub, dict) and isinstance(sub.get("message"), dict) and sub["message"].get("text"):
                    post_text = sub["message"]["text"]
                    break

        attached = node.get("attached_story") or {}
        shared_msg = (attached.get("message") or {}).get("text") if isinstance(attached.get("message"), dict) else ""
        full_text = "\n\n".join([t for t in [post_text, shared_msg] if t])

        pub_dt = find_story_timestamp(node)
        if not pub_dt and isinstance(sfv.get("creation_story"), dict):
            pub_dt = find_story_timestamp(sfv["creation_story"])

        actors = (
            node.get("actors")
            or (node.get("creation_story") or {}).get("actors")
            or (sfv.get("creation_story") or {}).get("actors")
            or ([node["owner"]] if isinstance(node.get("owner"), dict) else [])
            or ([node["video_owner"]] if isinstance(node.get("video_owner"), dict) else [])
            or ([sfv["video_owner"]] if isinstance(sfv.get("video_owner"), dict) else [])
        )
        author = actors[0] if actors else {}
        author_name = author.get("name") or ""
        author_id = str(author.get("id") or "")
        author_url = author.get("url") or (f"https://www.facebook.com/{author_id}" if author_id else "")

        react_info = parse_reactions_safe(node, is_post=True)
        total_comments, total_shares = parse_counts_deep(node)

        if isinstance(node.get("creation_story"), dict) and (total_comments is None or total_shares is None):
            cs_cmts, cs_shares = parse_counts_deep(node["creation_story"])
            if total_comments is None:
                total_comments = cs_cmts
            if total_shares is None:
                total_shares = cs_shares

        raw_url = node.get("wwwURL") or node.get("url") or ""
        is_reel = is_reel_mode or "/reel/" in raw_url or typename in ("Reel", "ShortFormVideo") or bool(sfv)
        is_video = is_reel or typename == "Video" or "/videos/" in raw_url

        if is_reel:
            post_url = f"https://www.facebook.com/reel/{pid}"
        elif raw_url:
            post_url = raw_url
        else:
            post_url = f"https://www.facebook.com/{pid}"

        has_real_data = bool(
            full_text
            or pub_dt
            or author_id
            or react_info["total"] != ""
            or total_comments is not None
            or total_shares is not None
        )
        if not has_real_data:
            continue
        
              
        upsert_post_store(posts_store, pid, {
            "post_url": post_url,
            "post_type": "reel" if is_reel else ("shared_post" if shared_msg else ("video" if is_video else "post")),
            "author_name": author_name,
            "author_id": author_id,
            "author_url": author_url,
            "published_dt": pub_dt,
            "text": full_text,
            "post_text": post_text,
            "shared_text": shared_msg,
            "total_reactions": react_info["total"],
            "total_comments": total_comments,
            "total_shares": total_shares,
            "react_detail": react_info["detail"],
        })


    # Bước 4: Vét chỉ số từ các gói Feedback / ShortFormVideoFeedback rời
    if valid_ids:
        target_key_pid = primary_post_id or next(iter(valid_ids))
        current_post_url = (posts_store.get(target_key_pid) or {}).get("post_url", "")
        is_photo_target = "/photo" in current_post_url or any(
            "/photo" in str((p or {}).get("post_url", "")) for p in posts_store.values()
        )

        for node in walk_json(payload_data):
            if not isinstance(node, dict):
                continue
            if node.get("__typename") in ("Feedback", "ShortFormVideoFeedback"):
                sub_target = str(node.get("subscription_target_id") or "")
                fb_decoded_ids = set(decode_all_fb_ids(node.get("id")))
                # Bỏ qua Feedback của từng bình luận hoặc của Reel gợi ý
                if len(fb_decoded_ids) >= 2 or any(cid in known_comment_ids for cid in fb_decoded_ids):
                    continue
                if is_reel_mode and ((sub_target in excluded_ids) or bool(fb_decoded_ids & excluded_ids)):
                    continue

                is_exact = (sub_target in valid_ids) or bool(fb_decoded_ids & valid_ids)
                # Với trang /photo?fbid=..., gói Feedback bao ngoài của bài đăng mang story_id
                is_photo_outer_fb = is_photo_target and not is_reel_mode

                if is_exact:
                    react_info = parse_reactions_safe(node, is_post=True)
                    total_comments, total_shares = parse_counts_deep(node)
                    if react_info["total"] != "" or total_comments is not None or total_shares is not None:
                        upsert_post_store(posts_store, target_key_pid, {
                            "total_reactions": react_info["total"],
                            "total_comments": total_comments,
                            "total_shares": total_shares,
                            "react_detail": react_info["detail"],
                        })
                elif is_photo_outer_fb:
                    total_comments, total_shares = parse_counts_deep(node)
                    if total_comments is not None or total_shares is not None:
                        upsert_post_store(posts_store, target_key_pid, {
                            "total_comments": total_comments,
                            "total_shares": total_shares,
                        })


def link_orphan_replies_by_mention(post_cmts: list):
    sorted_cmts = sorted(post_cmts, key=lambda x: x.get("comment_time") or "")
    last_root_by_name = {}

    for c in sorted_cmts:
        if c["comment_level"] == "root":
            cname = (c.get("commenter_name") or "").strip()
            if cname:
                last_root_by_name[cname] = c["comment_id"]
        elif c["comment_level"] == "reply" and not c.get("parent_comment_id"):
            target_name = (c.get("reply_to_name") or "").strip()
            if target_name and target_name in last_root_by_name:
                c["parent_comment_id"] = last_root_by_name[target_name]


# ---------------- TIỆN ÍCH URL & TƯƠNG TÁC GIAO DIỆN ----------------
def normalize_post_url(raw_url: str) -> tuple:
    """Chuẩn hóa URL bài viết/video/reel/ảnh và trích xuất post_id (nếu có ID số)."""
    raw_url = raw_url.strip()
    parsed = urlparse(raw_url)
    path = parsed.path.strip("/")
    query = parse_qs(parsed.query)

    m_reel = re.search(r"/reel/(\d+)", parsed.path)
    if m_reel:
        reel_id = m_reel.group(1)
        return f"https://www.facebook.com/reel/{reel_id}", reel_id

    post_indicators = ["/posts/", "/videos/", "/watch", "/permalink/", "story.php", "photo.php", "/photo", "pfbid"]
    has_indicator = any(ind in raw_url for ind in post_indicators)
    has_numeric_id = bool(re.search(r"(\d{10,})", path)) or any(
        k in query and query[k][0].isdigit() for k in ["story_fbid", "v", "fbid"]
    )

    if not has_indicator and not has_numeric_id:
        return None, ""

    keep_params = [f"{k}={query[k][0]}" for k in ["story_fbid", "id", "v", "fbid", "set"] if k in query]
    clean = f"https://www.facebook.com/{path}"
    if keep_params:
        clean += "?" + "&".join(keep_params)

    post_id = ""
    for k in ["story_fbid", "v", "fbid"]:
        if k in query and query[k][0].isdigit():
            post_id = query[k][0]
            break
    if not post_id:
        nums = re.findall(r"(\d{10,})", clean)
        post_id = nums[-1] if nums else ""

    return clean, post_id


def init_csv(filepath: str, fieldnames: list):
    exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    f = open(filepath, mode="a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not exists:
        writer.writeheader()
    return f, writer


def open_reel_comments_panel(page):
    if "/reel/" not in page.url:
        return
    try:
        aria_btn = page.locator(
            "div[role='button'][aria-label*='Bình luận'], div[role='button'][aria-label*='Comment']"
        ).first
        if aria_btn.is_visible(timeout=2000):
            aria_btn.click(timeout=2000)
            time.sleep(2.0)
            print("    -> Đã mở ngăn bình luận của Reel.")
            return
    except Exception:
        pass


def switch_to_all_comments(page):
    filter_patterns = [r"Most relevant", r"Phù hợp nhất", r"Top comments", r"Bình luận hàng đầu"]
    for pat in filter_patterns:
        try:
            btn = page.locator("div[role='button'], span[role='button']").filter(has_text=re.compile(pat, re.I)).first
            if btn.is_visible(timeout=1500):
                btn.click(timeout=2000)
                time.sleep(1.2)
                all_opt = page.locator("div[role='menuitem'], div[role='menuitemradio'], span").filter(
                    has_text=re.compile(r"^(All comments|Tất cả bình luận)$", re.I)
                ).first
                if all_opt.is_visible(timeout=2000):
                    all_opt.click(timeout=2000)
                    time.sleep(2.5)
                    print("    -> Đã chuyển bộ lọc sang 'Tất cả bình luận'.")
                return
        except Exception:
            continue


def expand_comments_and_replies(page, comments_store: dict, pid: str):
    open_reel_comments_panel(page)
    switch_to_all_comments(page)

    more_cmt_patterns = [
        r"View more comments",
        r"View previous comments",
        r"Xem thêm bình luận",
        r"Xem các bình luận trước",
    ]
    reply_patterns = [
        r"\d+\s*phản hồi",
        r"Xem thêm phản hồi",
        r"\d+\s*repl(y|ies)",
        r"View more repl",
    ]

    no_new_cmt_rounds = 0
    for round_idx in range(1, MAX_COMMENT_LOAD_ROUNDS + 1):
        before_cnt = sum(1 for (p_id, _) in comments_store.keys() if p_id == pid)
        clicked_any = False

        for pat in more_cmt_patterns:
            buttons = page.locator("div[role='button'], span[role='button']").filter(has_text=re.compile(pat, re.I))
            for i in range(min(buttons.count(), 3)):
                try:
                    btn = buttons.nth(i)
                    if btn.is_visible():
                        btn.scroll_into_view_if_needed(timeout=1500)
                        btn.click(timeout=2000)
                        clicked_any = True
                        time.sleep(random.uniform(1.4, 2.2))
                except Exception:
                    continue

        for pat in reply_patterns:
            r_buttons = page.locator("div[role='button'], span[role='button']").filter(has_text=re.compile(pat, re.I))
            for i in range(min(r_buttons.count(), 8)):
                try:
                    rbtn = r_buttons.nth(i)
                    if rbtn.is_visible():
                        rbtn.scroll_into_view_if_needed(timeout=1000)
                        rbtn.click(timeout=1500)
                        clicked_any = True
                        time.sleep(random.uniform(0.9, 1.4))
                except Exception:
                    continue

        try:
            dialog = page.locator("div[role='dialog']").last
            if dialog.is_visible(timeout=500):
                dialog.hover()
                page.mouse.wheel(0, 1500)
            elif "/reel/" in page.url:
                page.mouse.move(1150, 500)
                page.mouse.wheel(0, 1500)
            else:
                page.mouse.wheel(0, 1200)
        except Exception:
            page.mouse.wheel(0, 1200)

        time.sleep(1.5)
        root_cnt = sum(1 for (p_id, _), c in comments_store.items() if p_id == pid and c["comment_level"] == "root")
        rep_cnt = sum(1 for (p_id, _), c in comments_store.items() if p_id == pid and c["comment_level"] == "reply")
        print(f"    [Vòng cmt {round_idx}/{MAX_COMMENT_LOAD_ROUNDS}] Root: {root_cnt} | Replies: {rep_cnt}")

        if (root_cnt + rep_cnt) == before_cnt and not clicked_any:
            no_new_cmt_rounds += 1
            if no_new_cmt_rounds >= 3:
                break
        else:
            no_new_cmt_rounds = 0


def launch_real_browser(p):
    launch_args = [
        "--disable-blink-features=AutomationControlled",
        "--no-sandbox",
    ]
    for channel in ["chrome", "msedge", None]:
        try:
            kwargs = {
                "user_data_dir": BROWSER_PROFILE_DIR,
                "headless": False,
                "viewport": {"width": 1366, "height": 900},
                "args": launch_args,
            }
            if channel:
                kwargs["channel"] = channel
            context = p.chromium.launch_persistent_context(**kwargs)
            print(f"[OK] Đã khởi động trình duyệt thành công (channel={channel or 'chromium'}).")
            return context
        except Exception as e:
            print(f"[INFO] Không mở được channel={channel}: {e}")
    raise RuntimeError("Không thể khởi động trình duyệt nào.")


def clean_scraped_caption(raw_text: str) -> str:
    """Loại bỏ các cụm nút giao diện bị dính vào cuối caption (Hide translation, See less, Xem thêm...)."""
    if not raw_text:
        return ""
    cleaned = re.sub(
        r"(?:\s*(?:Hide translation|See original|See translation|Ẩn bản dịch|Xem bản gốc|Xem bản dịch|See less|See more|Thu gọn|Xem thêm)\s*)+$",
        "",
        raw_text.strip(),
        flags=re.I,
    )
    return cleaned.strip()


def parse_dom_date_text(raw_str: str) -> str:
    """Chuyển đổi chuỗi ngày đăng hiển thị trên giao diện (cả tiếng Anh, tiếng Việt và thời gian tương đối)."""
    if not raw_str:
        return ""
    s = raw_str.strip()
    now = datetime.now()

    # 1. Dạng tiếng Việt: "19 tháng 11, 2026" hoặc "19 tháng 11"
    m_vn = re.search(r"(\d{1,2})\s+tháng\s+(\d{1,2})(?:,?\s*(\d{4}))?", s, re.I)
    if m_vn:
        d, m, y = int(m_vn.group(1)), int(m_vn.group(2)), int(m_vn.group(3) or now.year)
        return f"{y:04d}-{m:02d}-{d:02d} 00:00:00"

    # 2. Dạng tiếng Anh: "November 19, 2026" hoặc "November 19" hoặc "Nov 19"
    en_months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    m_en = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})(?:,?\s*(\d{4}))?\b",
        s,
        re.I,
    )
    if m_en:
        m = en_months[m_en.group(1)[:3].lower()]
        d = int(m_en.group(2))
        y = int(m_en.group(3) or now.year)
        return f"{y:04d}-{m:02d}-{d:02d} 00:00:00"

    # 3. Dạng dd/mm/yyyy
    m_slash = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m_slash:
        d, m, y = int(m_slash.group(1)), int(m_slash.group(2)), int(m_slash.group(3))
        return f"{y:04d}-{m:02d}-{d:02d} 00:00:00"

    # 4. Dạng thời gian tương đối: "2d", "3h", "2 ngày", "5 giờ", "1 tuần"
    m_rel = re.search(r"^(\d+)\s*(d|ngày|days?|h|giờ|hours?|w|tuần|weeks?|m|phút|mins?)\b", s, re.I)
    if m_rel:
        val = int(m_rel.group(1))
        unit = m_rel.group(2).lower()
        if unit.startswith(("d", "ngày")):
            dt = now - timedelta(days=val)
        elif unit.startswith(("h", "giờ")):
            dt = now - timedelta(hours=val)
        elif unit.startswith(("w", "tuần")):
            dt = now - timedelta(weeks=val)
        else:
            dt = now - timedelta(minutes=val)
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    return ""


def extract_native_metrics_from_scripts(page, target_pid: str, pdata: dict):
    """Đọc caption gốc, timestamp và metrics từ <script> của Reel & Photo."""
    is_reel = "/reel/" in page.url
    is_photo = "/photo" in page.url
    if not (is_reel or is_photo) or not target_pid:
        return

    try:
        script_texts = page.locator("script[type='application/json']").all_inner_texts()
        related_ids = {target_pid}

        # Lượt 1: Tìm các node chứa target_pid để thu thập caption, timestamp và feedback_id
        for st in script_texts:
            if target_pid not in st:
                continue
            try:
                data = json.loads(st)
            except Exception:
                continue

            for node in walk_json(data):
                if not isinstance(node, dict):
                    continue
                node_ids = set()
                for k in ["id", "legacy_fbid", "video_id", "post_id", "subscription_target_id"]:
                    node_ids.update(decode_all_fb_ids(node.get(k)))
                if target_pid not in node_ids:
                    continue


                # Gom thêm ID của feedback gắn với Reel/Photo này
                for sub_key in ["feedback", "creation_story", "short_form_video_context"]:
                    sub_obj = node.get(sub_key)
                    if isinstance(sub_obj, dict):
                        for k in ["id", "legacy_fbid", "post_id", "subscription_target_id"]:
                            related_ids.update(decode_all_fb_ids(sub_obj.get(k)))
                        sub_fb = sub_obj.get("feedback")
                        if isinstance(sub_fb, dict):
                            for k in ["id", "subscription_target_id"]:
                                related_ids.update(decode_all_fb_ids(sub_fb.get(k)))

                if is_reel:
                    if not pdata.get("published_dt"):
                        dt = find_story_timestamp(node)
                        if dt:
                            pdata["published_dt"] = dt

                    for msg_holder in [
                        node,
                        node.get("creation_story") or {},
                        (node.get("short_form_video_context") or {}).get("creation_story") or {},
                    ]:
                        if isinstance(msg_holder, dict) and isinstance(msg_holder.get("message"), dict):
                            raw_msg = (msg_holder["message"].get("text") or "").strip()
                            if raw_msg:
                                pdata["text"] = clean_scraped_caption(raw_msg)
                                pdata["post_text"] = clean_scraped_caption(raw_msg)
                                break

                react_info = parse_reactions_safe(node, is_post=True)
                if react_info["total"] != "":
                    cur_r = pdata.get("total_reactions", "")
                    if cur_r == "" or int(react_info["total"]) > int(cur_r):
                        pdata["total_reactions"] = react_info["total"]
                if react_info["detail"]:
                    if not pdata.get("react_detail"):
                        pdata["react_detail"] = react_info["detail"]
                    else:
                        for rk, rv in react_info["detail"].items():
                            pdata["react_detail"][rk] = max(pdata["react_detail"].get(rk, 0), rv)

                c_cnt, s_cnt = parse_counts_deep(node)
                if c_cnt is not None:
                    cur_c = pdata.get("total_comments", "")
                    if cur_c == "" or int(c_cnt) > int(cur_c):
                        pdata["total_comments"] = c_cnt
                if s_cnt is not None:
                    cur_s = pdata.get("total_shares", "")
                    if cur_s == "" or int(s_cnt) > int(cur_s):
                        pdata["total_shares"] = s_cnt

        # Lượt 2: Quét tất cả gói Feedback khớp với related_ids
        for st in script_texts:
            try:
                data = json.loads(st)
            except Exception:
                continue
            for node in walk_json(data):
                if not isinstance(node, dict):
                    continue
                if node.get("__typename") not in ("Feedback", "ShortFormVideoFeedback"):
                    continue

                fb_ids = set(decode_all_fb_ids(node.get("id")))
                sub_t = str(node.get("subscription_target_id") or "")
                if sub_t.isdigit():
                    fb_ids.add(sub_t)

                if len(fb_ids) >= 2:
                    continue

                is_match = bool(fb_ids & related_ids)
                if is_match or (is_photo and len(fb_ids) == 1):
                    c_cnt, s_cnt = parse_counts_deep(node)
                    if c_cnt is not None:
                        cur_c = pdata.get("total_comments", "")
                        if cur_c == "" or int(c_cnt) > int(cur_c):
                            pdata["total_comments"] = c_cnt
                    if s_cnt is not None:
                        cur_s = pdata.get("total_shares", "")
                        if cur_s == "" or int(s_cnt) > int(cur_s):
                            pdata["total_shares"] = s_cnt

                    if is_match:
                        react_info = parse_reactions_safe(node, is_post=True)
                        if react_info["total"] != "":
                            cur_r = pdata.get("total_reactions", "")
                            if cur_r == "" or int(react_info["total"]) > int(cur_r):
                                pdata["total_reactions"] = react_info["total"]
                        if react_info["detail"]:
                            if not pdata.get("react_detail"):
                                pdata["react_detail"] = react_info["detail"]
                            else:
                                for rk, rv in react_info["detail"].items():
                                    pdata["react_detail"][rk] = max(pdata["react_detail"].get(rk, 0), rv)
    except Exception:
        pass


def scrape_dom_fallback(page, pdata: dict, target_pid: str = ""):
    """Đọc bổ sung caption nguyên bản, ngày đăng và các chỉ số reactions/comments/shares từ JSON & DOM cho Reel & Photo."""
    is_reel = "/reel/" in page.url
    is_photo = "/photo" in page.url
    if not (is_reel or is_photo):
        return

    extract_native_metrics_from_scripts(page, target_pid, pdata)

    # Bấm "See original" / "Xem bản gốc" và "See more" / "Xem thêm" nếu có trên màn hình
    for orig_pat in [r"^(See original|Xem bản gốc)$", r"^(See more|Xem thêm)$"]:
        try:
            btn = page.locator("div[role='button'], span[role='button']").filter(
                has_text=re.compile(orig_pat, re.I)
            ).first
            if btn.is_visible(timeout=1000):
                btn.click(timeout=1500)
                time.sleep(0.8)
        except Exception:
            pass

    try:
        dom_info = page.evaluate("""(isReel) => {
            const res = { likes: '', comments: '', shares: '', caption: '', dateText: '' };

            if (isReel) {
                const actionMap = [
                    { key: 'likes', re: /^(Like|Thích|Unlike|Bỏ thích)$/i, ariaNumRe: /(thích|like|cảm xúc|reaction)/i },
                    { key: 'comments', re: /^(Comment|Bình luận)$/i, ariaNumRe: /(bình luận|comment)/i },
                    { key: 'shares', re: /^(Share|Chia sẻ)$/i, ariaNumRe: /(chia sẻ|share)/i },
                ];
                const allAria = Array.from(document.querySelectorAll('[aria-label]'));
                for (const item of actionMap) {
                    for (const el of allAria) {
                        const aria = (el.getAttribute('aria-label') || '').trim();
                        if (!aria) continue;
                        if (item.ariaNumRe.test(aria) && /\\d/.test(aria)) {
                            res[item.key] = aria;
                            break;
                        }
                        if (item.re.test(aria)) {
                            let curr = el;
                            for (let d = 0; d < 4 && curr; d++) {
                                const spans = Array.from(curr.querySelectorAll('span')).map(s => (s.innerText || '').trim());
                                const numVal = spans.find(t => /^[\\d.,]+\\s*(k|nghìn|m|triệu)?$/i.test(t));
                                if (numVal) {
                                    res[item.key] = numVal;
                                    break;
                                }
                                curr = curr.parentElement;
                            }
                        }
                        if (res[item.key]) break;
                    }
                }

                const nodes = Array.from(document.querySelectorAll('div[dir="auto"], span[dir="auto"], a[role="link"]'));
                for (const d of nodes) {
                    if (d.closest('[role="dialog"]')) continue;
                    const t = (d.innerText || '').trim();
                    if (!t || t.length < 2) continue;

                    if (!res.dateText && t.length < 35) {
                        if (/(\\d{1,2}\\s+tháng\\s+\\d{1,2}|\\d{1,2}\\/\\d{1,2}\\/\\d{4}|\\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\\s+\\d{1,2}|^\\d+\\s*(?:d|h|w|m|ngày|giờ|tuần|phút)\\b)/i.test(t)) {
                            res.dateText = t;
                        }
                    }
                    if (t.length > res.caption.length && t.length < 3000 && !/^(Bình luận|Chia sẻ|Thích|Xem thêm|Theo dõi|Like|Comment|Share|Follow)/i.test(t)) {
                        res.caption = t;
                    }
                }
            } else {
                const allTexts = Array.from(document.querySelectorAll('span, div[role="button"], [aria-label]'))
                    .map(el => ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '')).trim())
                    .filter(t => t.length > 0 && t.length < 60);

                for (const t of allTexts) {
                    const mc = t.match(/([\\d.,]+\\s*(?:k|nghìn|m|triệu)?)\\s*(?:comments?|bình luận)/i);
                    if (mc && !res.comments) res.comments = mc[1];
                    const ms = t.match(/([\\d.,]+\\s*(?:k|nghìn|m|triệu)?)\\s*(?:shares?|lượt chia sẻ)/i);
                    if (ms && !res.shares) res.shares = ms[1];
                }
            }
            return res;
        }""", is_reel)

        # Nếu là Reel và đã biết total_comments (vd: 520, 99) nhưng vẫn thiếu reactions hoặc shares:
        # Quét cột nút bấm bên phải video nơi 3 số [Likes, Comments, Shares] xếp thẳng hàng dọc
        if is_reel and (pdata.get("total_reactions", "") == "" or pdata.get("total_shares", "") == ""):
            reel_bar_nums = page.evaluate("""() => {
                // Tìm các thẻ span/div hiển thị số ngắn (vd: "1,2K", "520", "45") nằm ở nửa bên phải màn hình (x > window.innerWidth * 0.45)
                const halfW = window.innerWidth * 0.45;
                const items = [];
                const els = Array.from(document.querySelectorAll('span, div[role="button"]'));
                for (const el of els) {
                    if (el.children.length > 0) continue;
                    const txt = (el.innerText || '').trim();
                    if (!/^[\\d.,]+\\s*(k|nghìn|m|triệu)?$/i.test(txt)) continue;
                    const rect = el.getBoundingClientRect();
                    if (rect.width > 0 && rect.height > 0 && rect.left >= halfW && rect.top >= 60 && rect.top <= window.innerHeight - 40) {
                        items.push({ txt, x: Math.round(rect.left), y: Math.round(rect.top) });
                    }
                }
                // Nhóm các số thẳng cột dọc (chênh lệch tọa độ X <= 35px) và sắp xếp từ trên xuống dưới theo Y
                items.sort((a, b) => a.y - b.y);
                return items;
            }""")

            if reel_bar_nums and len(reel_bar_nums) >= 2:
                # Lọc ra cụm thẳng cột dọc (cùng tọa độ X ± 35px)
                best_col = []
                for anchor in reel_bar_nums:
                    col = [it for it in reel_bar_nums if abs(it["x"] - anchor["x"]) <= 35]
                    if len(col) > len(best_col):
                        best_col = col

                # Loại bỏ các phần tử trùng tọa độ Y (nếu có)
                dedup_col = []
                for it in best_col:
                    if not dedup_col or abs(it["y"] - dedup_col[-1]["y"]) > 15:
                        dedup_col.append(it)

                parsed_col = [(it["txt"], parse_vn_or_en_number(it["txt"])) for it in dedup_col]
                known_cmt = pdata.get("total_comments", "")

                # Nếu khớp vị trí của known_cmt trong cột [Likes, Comments, Shares]
                matched_idx = -1
                if known_cmt != "":
                    for i, (_, val) in enumerate(parsed_col):
                        if val == int(known_cmt):
                            matched_idx = i
                            break

                if matched_idx != -1:
                    if matched_idx >= 1 and parsed_col[matched_idx - 1][1] is not None:
                        if pdata.get("total_reactions", "") == "":
                            pdata["total_reactions"] = parsed_col[matched_idx - 1][1]
                    if matched_idx + 1 < len(parsed_col) and pdata.get("total_shares", "") == "" and parsed_col[matched_idx + 1][1] is not None:
                        pdata["total_shares"] = parsed_col[matched_idx + 1][1]
                elif len(parsed_col) >= 3:
                    if parsed_col[0][1] is not None:
                        if pdata.get("total_reactions", "") == "":
                            pdata["total_reactions"] = parsed_col[0][1]
                    if pdata.get("total_shares", "") == "" and parsed_col[2][1] is not None:
                        pdata["total_shares"] = parsed_col[2][1]

        if dom_info:
            if pdata.get("total_reactions", "") == "" and dom_info.get("likes"):
                val = parse_vn_or_en_number(dom_info["likes"])
                if val is not None:
                    pdata["total_reactions"] = val
            if dom_info.get("comments"):
                val = parse_vn_or_en_number(dom_info["comments"])
                if val is not None:
                    cur_c = pdata.get("total_comments", "")
                    if cur_c == "" or val > int(cur_c):
                        pdata["total_comments"] = val
            if dom_info.get("shares"):
                val = parse_vn_or_en_number(dom_info["shares"])
                if val is not None:
                    cur_s = pdata.get("total_shares", "")
                    if cur_s == "" or val > int(cur_s):
                        pdata["total_shares"] = val

            if is_reel and not pdata.get("text") and dom_info.get("caption"):
                cleaned_cap = clean_scraped_caption(dom_info["caption"])
                if cleaned_cap:
                    pdata["text"] = cleaned_cap
                    pdata["post_text"] = cleaned_cap

            if not pdata.get("published_dt") and dom_info.get("dateText"):
                parsed_date = parse_dom_date_text(dom_info["dateText"])
                if parsed_date:
                    pdata["published_dt"] = datetime.strptime(parsed_date, "%Y-%m-%d %H:%M:%S")
    except Exception:
        pass


        
# ---------------- LUỒNG CHẠY CHÍNH ----------------
def main():
    state = load_checkpoint()
    print(
        f"[CHECKPOINT] Đã tải: {len(state['completed_targets'])} link xong | "
        f"{len(state['scraped_post_ids'])} bài viết đã lưu."
    )

    posts_file, posts_writer = init_csv(OUTPUT_POSTS_CSV, POST_FIELDS)
    cmts_file, cmts_writer = init_csv(OUTPUT_COMMENTS_CSV, COMMENT_FIELDS)

    with open(INPUT_CSV, mode="r", encoding="utf-8-sig") as f:
        targets = list(csv.DictReader(f))

    with sync_playwright() as p:
        context = launch_real_browser(p)
        page = context.pages[0] if context.pages else context.new_page()

        print("[KIỂM TRA ĐĂNG NHẬP] Đang mở Facebook...")
        page.goto("https://www.facebook.com/", wait_until="domcontentloaded", timeout=60000)
        time.sleep(3)
        if page.locator("input[name='email']").count() > 0 or "login" in page.url:
            print("\n" + "=" * 60)
            print("BẠN CHƯA ĐĂNG NHẬP FACEBOOK TRÊN PROFILE NÀY.")
            print("1. Hãy đăng nhập nick phụ trực tiếp trên cửa sổ trình duyệt vừa mở.")
            print("2. Đợi trang chủ Facebook hiện lên đầy đủ.")
            input("3. Quay lại đây và nhấn phím ENTER để bắt đầu cào... ")
            print("=" * 60 + "\n")

        posts_store = {}
        comments_store = {}
        known_comment_ids = set()
        current_target = {"primary_id": "", "valid_ids": set(), "excluded_ids": set(), "is_reel": False}

        def handle_response(response):
            if "/api/graphql/" in response.url and response.status == 200:
                try:
                    raw_text = response.text()
                    for line in raw_text.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("for (;;);"):
                            line = line[len("for (;;);"):]
                        data = json.loads(line)
                        extract_stories_and_comments_from_payload(
                            data,
                            posts_store,
                            comments_store,
                            current_target["primary_id"],
                            current_target["valid_ids"],
                            current_target["excluded_ids"],
                            known_comment_ids,
                            current_target["is_reel"],
                        )
                except Exception:
                    pass

        page.on("response", handle_response)

        try:
            for idx, row in enumerate(targets, start=1):
                raw_url = (row.get("url") or "").strip()
                if not raw_url:
                    continue

                clean_url, post_id = normalize_post_url(raw_url)
                if not clean_url:
                    print(f"\n[{idx}/{len(targets)}] BỎ QUA (URL không phải link bài viết/reel/ảnh): {raw_url}")
                    continue

                if clean_url in state["completed_targets"] or (post_id and post_id in state["scraped_post_ids"]):
                    print(f"\n[{idx}/{len(targets)}] BỎ QUA (đã cào trước đó): {clean_url}")
                    continue

                print(f"\n[{idx}/{len(targets)}] Đang mở: {clean_url} | Tác giả: {row.get('author_name')}")

                posts_store.clear()
                comments_store.clear()
                known_comment_ids.clear()
                is_reel_url = "/reel/" in clean_url
                current_target["primary_id"] = post_id
                current_target["valid_ids"] = {post_id} if post_id else set()
                current_target["excluded_ids"] = set()
                current_target["is_reel"] = is_reel_url

                page.goto(clean_url, wait_until="domcontentloaded", timeout=60000)
                time.sleep(random.uniform(4.5, 6.5))

                if not post_id:
                    _, redirected_id = normalize_post_url(page.url)
                    if redirected_id:
                        post_id = redirected_id
                        current_target["primary_id"] = post_id
                        current_target["valid_ids"].add(post_id)

                script_texts = page.locator("script[type='application/json']").all_inner_texts()
                for st in script_texts:
                    try:
                        extract_stories_and_comments_from_payload(
                            json.loads(st),
                            posts_store,
                            comments_store,
                            current_target["primary_id"],
                            current_target["valid_ids"],
                            current_target["excluded_ids"],
                            known_comment_ids,
                            current_target["is_reel"],
                        )
                    except Exception:
                        pass

                target_pid = post_id or (list(posts_store.keys())[0] if posts_store else "")
                if not target_pid:
                    print(f"  [CẢNH BÁO] Không xác định được post_id cho link: {clean_url}. Bỏ qua.")
                    continue

                current_target["primary_id"] = target_pid
                current_target["valid_ids"].add(target_pid)
                orphan_keys = [k for k in list(comments_store.keys()) if k[0] != target_pid]
                for old_k in orphan_keys:
                    c_item = comments_store.pop(old_k)
                    c_item["post_id"] = target_pid
                    merge_comment_row(comments_store, target_pid, c_item)

                if target_pid not in posts_store:
                    upsert_post_store(posts_store, target_pid, {
                        "post_url": clean_url,
                        "post_type": "reel" if is_reel_url else "post",
                        "author_name": (row.get("author_name") or "").strip(),
                    })

                # Đọc bổ sung từ <script> và DOM trước khi mở khung comment che mất giao diện Reel / Photo
                scrape_dom_fallback(page, posts_store[target_pid], target_pid)

                expand_comments_and_replies(page, comments_store, target_pid)

                post_cmts = [c for (p_id, _), c in comments_store.items() if p_id == target_pid]
                link_orphan_replies_by_mention(post_cmts)

                actual_reply_counts = {}
                for c in post_cmts:
                    if c["comment_level"] == "reply" and c["parent_comment_id"]:
                        actual_reply_counts[c["parent_comment_id"]] = actual_reply_counts.get(c["parent_comment_id"], 0) + 1
                for c in post_cmts:
                    if c["comment_level"] == "root":
                        c["reply_count"] = max(c.get("reply_count") or 0, actual_reply_counts.get(c["comment_id"], 0))

                pdata = posts_store[target_pid]
                    
                # Nếu total_comments của post vẫn trống mà thực tế đã cào được bình luận -> điền len(post_cmts) làm fallback
                if pdata.get("total_comments", "") == "" and len(post_cmts) > 0:
                    pdata["total_comments"] = len(post_cmts)

                if not pdata.get("text") and "/photo" not in clean_url:
                    try:
                        page_title = page.title()
                        if page_title and "Facebook" not in page_title:
                            pdata["text"] = clean_scraped_caption(page_title)
                            pdata["post_text"] = clean_scraped_caption(page_title)
                    except Exception:
                        pass

                detail = pdata.get("react_detail") or {}
                pub_dt = pdata.get("published_dt")
                pub_str = pub_dt.strftime("%Y-%m-%d %H:%M:%S") if pub_dt else ""

                post_row = {
                    "post_id": target_pid,
                    "post_url": pdata.get("post_url") or clean_url,
                    "input_author_name": (row.get("author_name") or "").strip(),
                    "target_entity": (row.get("target_entity") or "").strip(),
                    "target_input": raw_url,
                    "post_type": pdata.get("post_type") or ("reel" if is_reel_url else "post"),
                    "author_name": pdata.get("author_name") or (row.get("author_name") or "").strip(),
                    "author_id": pdata.get("author_id") or "",
                    "author_url": pdata.get("author_url") or "",
                    "published_time": pub_str,
                    "text": clean_scraped_caption(pdata.get("text") or ""),
                    "post_text": clean_scraped_caption(pdata.get("post_text") or ""),
                    "shared_text": clean_scraped_caption(pdata.get("shared_text") or ""),
                    "total_reactions": pdata.get("total_reactions", ""),
                    "total_comments": pdata.get("total_comments", ""),
                    "total_shares": pdata.get("total_shares", ""),
                    "react_like": detail.get("like", "") if pdata.get("react_detail") else "",
                    "react_love": detail.get("love", "") if pdata.get("react_detail") else "",
                    "react_care": detail.get("care", "") if pdata.get("react_detail") else "",
                    "react_haha": detail.get("haha", "") if pdata.get("react_detail") else "",
                    "react_wow": detail.get("wow", "") if pdata.get("react_detail") else "",
                    "react_sad": detail.get("sad", "") if pdata.get("react_detail") else "",
                    "react_angry": detail.get("angry", "") if pdata.get("react_detail") else "",
                }
                posts_writer.writerow(post_row)
                posts_file.flush()

                if post_cmts:
                    cmts_writer.writerows(post_cmts)
                    cmts_file.flush()

                state["scraped_post_ids"].add(target_pid)
                state["completed_targets"].add(clean_url)
                save_checkpoint(state)

                print(
                    f"  + [ĐÃ LƯU & CHECKPOINT] Post {target_pid} ({pub_str or 'N/A'}) | "
                    f"Reacts: {post_row['total_reactions']} | {len(post_cmts)} comments/replies"
                )
                time.sleep(random.uniform(POST_SLEEP_MIN, POST_SLEEP_MAX))

            print("\n=> Đã hoàn thành toàn bộ danh sách trong links.csv!")

        except KeyboardInterrupt:
            print("\n[TẠM DỪNG] Đã nhận Ctrl+C. Toàn bộ dữ liệu và checkpoint đã được bảo toàn.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n[LỖI CHƯƠNG TRÌNH]: {e}")
        finally:
            posts_file.close()
            cmts_file.close()
            context.close()
            input("\nNhấn ENTER để đóng cửa sổ kết quả...")


if __name__ == "__main__":
    main()