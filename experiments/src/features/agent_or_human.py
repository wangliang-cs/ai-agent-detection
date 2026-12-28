"""Agent or Human? 单条提交的 39 项特征。输入须已遮蔽署名。
对应 https://anonymous.4open.science/r/agent-or-human-commits-7093/src/features
本文件只做计算。文件列表、改动统计、补丁三组资格须由采集和校验步骤分别确定。
"""
from collections import Counter
import json
from pathlib import Path
from posixpath import basename, splitext
import re
import numpy as np

VERBS = set(("add allow bump change clean cleanup create delete disable document drop "
             "enable ensure exclude fix handle ignore implement improve include introduce "
             "make merge move prevent refactor remove rename replace reset revert set skip "
             "support test update upgrade use").split())
LOCKS = set(("uv.lock package-lock.json yarn.lock pnpm-lock.yaml pipfile.lock poetry.lock "
             "cargo.lock go.sum gemfile.lock composer.lock").split())
GROUPS = {
    "code": "py js jsx ts tsx mjs cjs go rs java kt scala rb php cpp cxx cc c h hpp cs swift m mm dart lua pl sh bash zsh ps1 r jl ex exs clj cljs erl hs ml fs vb sql",
    "config": "yaml yml json toml ini cfg conf env properties xml gradle",
    "docs": "md rst adoc txt",
    "frontend": "css scss sass less html vue svelte",
}
CATEGORY = {"." + x: group for group, items in GROUPS.items() for x in items.split()}


def category(path):
    path = path.lower()
    if basename(path) in LOCKS:
        return "lock"
    if path.startswith(("test_", "test/", "tests/")) or any(
        x in path for x in ("_test.", "/test/", "/tests/", "__tests__", ".test.", ".spec.")
    ):
        return "test"
    return CATEGORY.get(splitext(basename(path))[1], "other")


def message_features(message):
    text = message or ""
    words = text.split()
    prefix = r"^(feat|fix|chore|docs|style|refactor|perf|test|build|ci|revert|wip)(\([^)]+\))?!?:\s"
    emoji = r"[\U0001f300-\U0001fadf\u2600-\u27bf\U0001f1e6-\U0001f1ff]"
    return {
        "msg_len_chars": len(text),
        "msg_len_lines": text.count("\n") + int(bool(text)),
        "msg_len_words": len(words),
        "msg_has_emoji": int(bool(re.search(emoji, text))),
        "msg_has_url": int(bool(re.search(r"https?://\S+", text))),
        "msg_has_code_fence": int(chr(96) * 3 in text),
        "msg_n_markdown_headers": len(re.findall(r"(?m)^#{1,6}\s", text)),
        "msg_n_markdown_bullets": len(re.findall(r"(?m)^[-*+]\s", text)),
        "msg_starts_imperative": int(bool(words) and words[0].lower() in VERBS),
        "msg_has_conventional_prefix": int(bool(re.match(prefix, text, re.I))),
    }


def added_lines(patches):
    for patch in patches:
        in_hunk = False
        for row in patch.split("\n"):
            if row.startswith("@@"):
                in_hunk = True
            elif row.startswith("+") and (in_hunk or not row.startswith("+++")):
                yield row[1:]


def code_features(lines):
    nonblank = [s for s in lines if s.strip()]
    n = len(nonblank) or 1
    names = [w for s in nonblank for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]+\b", s)]
    m = len(names) or 1
    depths = [len(s) - len(s.lstrip(" \t")) for s in lines]
    gaps = [len(g) for s in nonblank for g in re.findall(r"\S(\s+)\S", s)]
    chars = sum(map(len, lines))
    tokens = [w for s in lines for w in re.findall(r"\b\w+\b", s.lower())]
    freq = Counter(tokens)
    alpha = beta = None
    if len(tokens) >= 30:
        if len(freq) >= 5:
            ranks = np.arange(1, len(freq) + 1)
            values = sorted(freq.values(), reverse=True)
            alpha = -float(np.polyfit(np.log(ranks), np.log(values), 1)[0])
        seen, points = set(), []
        step = max(len(tokens) // 20, 1)
        for i, token in enumerate(tokens, 1):
            seen.add(token)
            if i % step == 0 or i == len(tokens):
                points.append((i, len(seen)))
        beta = float(np.polyfit(*np.log(points).T, 1)[0])
    return {
        "style_n_added_lines": len(nonblank),
        "style_indent_spaces_ratio": sum(s.startswith(" ") for s in nonblank) / n,
        "style_indent_tabs_ratio": sum(s.startswith("\t") for s in nonblank) / n,
        "style_trailing_ws_ratio": sum(s != s.rstrip() for s in nonblank) / n,
        "style_n_identifiers": len(names),
        "style_camelcase_ratio": sum(bool(re.match(r"^[a-z][a-z0-9]*[A-Z]", w)) for w in names) / m,
        "style_snake_case_ratio": sum(bool(re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)+", w)) for w in names) / m,
        "style_type_hint_density": sum(bool(re.search(r"(?::|->)\s*[A-Z]", s)) for s in nonblank) / n,
        "style_docstring_density": sum('"""' in s or "'''" in s for s in nonblank) / n,
        "style_whitespace_density": sum(s.count(" ") + s.count("\t") for s in lines) / (chars or 1),
        "style_blank_line_ratio": (len(lines) - len(nonblank)) / (len(lines) or 1),
        "style_indent_depth_variance": float(np.var(depths)) if depths else 0.0,
        "style_avg_intertoken_spaces": sum(gaps) / (len(gaps) or 1),
        "lex_n_tokens": len(tokens),
        "lex_n_unique_tokens": len(freq),
        "lex_zipf_alpha": alpha,
        "lex_heaps_beta": beta,
    }


def extract(masked_message, *, filenames=None, stats=None, masked_patches=None):
    """不合格的输入传 None。stats 为 (新增, 删除, 总改动, 可信文件数)。
    masked_patches 必须保留原始文件顺序。[] 表示已确认的空变更。
    """
    result = message_features(masked_message)
    paths = filenames or []
    types = Counter(map(category, paths))
    extensions = {splitext(basename(p.lower()))[1] for p in paths}
    result["files_n_distinct_extensions"] = len(extensions - {""}) if paths else None
    for group in (*GROUPS, "lock", "test", "other"):
        result[f"files_{group}_ratio"] = types[group] / len(paths) if paths else None
    if stats is None:
        a = d = total = count = None
    else:
        a, d, total, count = stats
        if min(stats) < 0 or total != a + d or (paths and count != len(paths)):
            raise ValueError("文件数量或改动统计冲突")
    result.update({
        "diff_add_del_ratio": a / (a + d) if stats and a + d else None,
        "diff_changes_per_file": total / count if count else None,
        "diff_is_single_file": int(count == 1) if stats else None,
        "diff_is_large": int(total > 500) if stats else None,
    })
    if masked_patches is not None and (any(p is None for p in masked_patches)
                                       or (paths and len(paths) != len(masked_patches))):
        raise ValueError("补丁不完整，请传 masked_patches=None")
    code = code_features(list(added_lines(masked_patches or [])))
    result.update(dict.fromkeys(code) if masked_patches is None else code)
    return result


def demo():
    """仅演示人工看过、无需遮蔽的一条记录。v3 缺独立文件总数，仅假设所见清单完整。"""
    import duckdb
    root = Path(__file__).resolve().parents[2]
    sha = "d6440ec5651b57f8c1ed951e0625b75673b33099"
    with duckdb.connect(str(root / "data/aidev_v3.duckdb"), read_only=True) as db:
        rows = db.execute("""
            SELECT c.message, d.filename, d.commit_stats_additions,
                   d.commit_stats_deletions, d.commit_stats_total, d.patch
            FROM commit_links c JOIN raw.pr_commit_details d USING(pr_id, sha)
            WHERE c.pr_id=3070144015 AND c.sha=?
        """, [sha]).fetchall()
    (message, path, a, d, total, patch), = rows
    if not patch or len(list(added_lines([patch]))) != a or sum(
        line.startswith("-") for line in patch.splitlines()
    ) != d:
        raise ValueError("示例 patch 与记录不符")
    features = extract(message, filenames=[path], stats=(a, d, total, 1), masked_patches=[patch])
    return {"demo_only": True, "pr_id": 3070144015, "sha": sha, "features": features}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
