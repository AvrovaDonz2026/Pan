#!/usr/bin/env python3
"""Multi-process zero-attribution seed corpus generator and Public Domain source orchestrator for Pan NMT.

Generates 100% self-synthesized seed rows across four modern domains:
  - ui       : Short UI / app strings (<= 16 tokens, b580_bucket=32)
  - entities : Business/finance/logistics/engineering sentences with exact entities (b580_bucket=32|64)
  - dialogue : Modern conversational/spoken utterances (b580_bucket=32)
  - tech     : Technical / API / cloud / ML-infra docs (b580_bucket=64)

Also includes a verified Public Domain Source Registry & streaming adapter with
strict code-level PD/CC0 filtering for PleIAs/common_corpus, LLM prompt export for
optional dialogue seed expansion, and SHA-256 hash-disjoint train/stress-eval splitting.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Public Domain Source Registry (verbatim URLs / HF IDs & strict license tags)
# ---------------------------------------------------------------------------

PD_SOURCE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "us_sec_edgar": {
        "name": "us_sec_edgar",
        "kind": "official_portal",
        "location": "https://www.sec.gov/data-research",
        "license": "Public Domain (17 U.S.C. § 105)",
        "lang": ["en"],
        "domains": ["finance", "legal", "entities"],
        "requires_row_filter": False,
        "notes": "US Federal Government securities filings and structured research datasets.",
    },
    "us_federal_register": {
        "name": "us_federal_register",
        "kind": "huggingface",
        "location": "agentdatafeed/us-federal-register",
        "license": "Public Domain (17 U.S.C. § 105)",
        "lang": ["en"],
        "domains": ["legal", "regulatory", "gov"],
        "requires_row_filter": False,
        "notes": "US Federal Register rules, notices, and official government publications.",
    },
    "uspto_filtered": {
        "name": "uspto_filtered",
        "kind": "huggingface",
        "location": "common-pile/uspto_filtered",
        "license": "Public Domain",
        "lang": ["en"],
        "domains": ["tech", "patents", "engineering"],
        "requires_row_filter": False,
        "notes": "Filtered USPTO patent corpus complementing self-synthesized tech seeds.",
    },
    "caselaw_access_project": {
        "name": "caselaw_access_project",
        "kind": "huggingface",
        "location": "common-pile/caselaw_access_project",
        "license": "Public Domain",
        "lang": ["en"],
        "domains": ["legal", "formal"],
        "requires_row_filter": False,
        "notes": "US judicial opinions from the Caselaw Access Project (PD subset).",
    },
    "common_corpus_pd_only": {
        "name": "common_corpus_pd_only",
        "kind": "huggingface",
        "location": "PleIAs/common_corpus",
        "license": "Public Domain / CC0",
        "lang": ["en", "zh", "multilingual"],
        "domains": ["general", "books", "gov", "science"],
        "requires_row_filter": True,
        "filter_policy": "MANDATORY code-level allowlist rejecting any row not explicitly tagged PD or CC0.",
        "notes": "Streams PleIAs/common_corpus with strict zero-attribution license verification.",
    },
    "institutional_books_hl": {
        "name": "institutional_books_hl",
        "kind": "huggingface",
        "location": "institutional/institutional-books-hl",
        "license": "Public Domain",
        "lang": ["en", "multilingual"],
        "domains": ["books", "literature", "history"],
        "requires_row_filter": False,
        "notes": "Harvard Institutional Library public-domain digitized books collection.",
    },
    "project_gutenberg": {
        "name": "project_gutenberg",
        "kind": "huggingface",
        "location": "common-pile/project_gutenberg",
        "license": "Public Domain",
        "lang": ["en"],
        "domains": ["literature", "books"],
        "requires_row_filter": False,
        "notes": "Public-domain literary works via Common Pile Project Gutenberg mirror.",
    },
    "prc_art5_laws": {
        "name": "prc_art5_laws",
        "kind": "statutory_pd",
        "location": "PRC Copyright Law Art. 5 official laws/regulations/documents",
        "license": "prc_art5",
        "lang": ["zh"],
        "domains": ["legal", "regulatory", "gov"],
        "requires_row_filter": False,
        "notes": "Laws, regulations, resolutions, decisions, orders, and official translations exempt from copyright under PRC Copyright Law Art. 5.",
    },
}

_ALLOWED_PD_CC0_TOKENS = {
    "pd",
    "pdm",
    "public domain",
    "public-domain",
    "public_domain",
    "public domain mark",
    "public domain (17 u.s.c. § 105)",
    "cc0",
    "cc-0",
    "cc0-1.0",
    "cc0 1.0",
    "zero",
    "prc_art5",
    "us-pd",
    "uspd",
}

_DISALLOWED_LICENSE_SUBSTRINGS = (
    "cc-by",
    "cc by",
    "by-sa",
    "by-nc",
    "by-nd",
    "gpl",
    "lgpl",
    "agpl",
    "mpl",
    "apache",
    "mit",
    "bsd",
    "all rights reserved",
    "non-commercial",
    "attribution",
    "proprietary",
)


def is_pd_or_cc0_row(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Strict code-level zero-attribution filter for PleIAs/common_corpus rows.

    Accepts ONLY rows carrying an explicit Public Domain or CC0 license field and
    rejects anything missing, unknown, or mentioning attribution/copyleft/NC licenses.
    """
    license_fields = ("license", "licence", "license_name", "rights", "pd_status", "open_type")
    candidates: List[str] = []
    for key in license_fields:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip().lower())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    candidates.append(item.strip().lower())

    meta = row.get("meta")
    if isinstance(meta, dict):
        for key in license_fields:
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip().lower())

    if not candidates:
        return False, "missing_license_field"

    joined = " | ".join(candidates)
    for bad in _DISALLOWED_LICENSE_SUBSTRINGS:
        if bad in joined:
            return False, f"disallowed_license_token:{bad}"

    for cand in candidates:
        normalized = re.sub(r"\s+", " ", cand.strip(" .;,()[]{}"))
        if normalized in _ALLOWED_PD_CC0_TOKENS:
            return True, f"accepted:{normalized}"
        if (
            "public domain" in normalized
            or "public_domain" in normalized
            or "public-domain" in normalized
            or re.search(r"\bcc0(?:[-\s]?1\.0)?\b", normalized)
        ):
            return True, f"accepted:{normalized}"

    return False, f"unrecognized_license:{joined[:80]}"


# ---------------------------------------------------------------------------
# Token estimation, hashing, bucketing helpers
# ---------------------------------------------------------------------------

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def estimate_tokens(text: str, lang: str) -> int:
    """Fast deterministic token estimator for b580 bucket assignment."""
    if lang == "zh":
        cjk = len(_CJK_CHAR_RE.findall(text))
        non_cjk = _CJK_CHAR_RE.sub(" ", text)
        latin_words = re.findall(r"[A-Za-z0-9_%{}&+\-.:/]+", non_cjk)
        punct = len(re.findall(r"[，。！？；：、“”‘’（）《》【】—…,.!?;:()\[\]]", non_cjk))
        return max(1, cjk + len(latin_words) + (punct + 1) // 2)
    return max(1, len(_EN_TOKEN_RE.findall(text)))


def assign_b580_bucket(token_count: int, max_bucket: int = 256) -> int:
    for bucket in (32, 64, 128, 256):
        if token_count <= bucket and bucket <= max_bucket:
            return bucket
    return max_bucket


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def make_row(
    src: str,
    lang: str,
    domain: str,
    b580_bucket: int,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "src": src,
        "lang": lang,
        "domain": domain,
        "license": "self_synthesized",
        "b580_bucket": b580_bucket,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Domain 1: UI / App Strings (<= 16 tokens, b580_bucket=32)
# ---------------------------------------------------------------------------

UI_EN_MENUS = [
    "&File", "&Edit", "&View", "&Insert", "&Format", "&Tools", "&Window", "&Help",
    "&Navigate", "&Refactor", "&Build", "&Run", "&Debug", "&Terminal", "&Tabs",
    "&Bookmarks", "&History", "&Workspace", "&Account", "&Settings", "&Preferences",
    "&Extensions", "&Plugins", "&Export", "&Import", "&Share", "&Print", "&Undo",
    "&Redo", "&Find", "&Replace", "&Select All", "&Zoom In", "&Zoom Out", "&Reset Zoom",
]

UI_EN_SHORTCUTS = [
    "Ctrl+S", "Ctrl+Shift+S", "Ctrl+O", "Ctrl+N", "Ctrl+W", "Ctrl+Q", "Ctrl+P",
    "Ctrl+Shift+P", "Ctrl+F", "Ctrl+H", "Ctrl+Z", "Ctrl+Y", "Ctrl+C", "Ctrl+V",
    "Ctrl+X", "Ctrl+A", "Ctrl+K", "Ctrl+Enter", "Alt+F4", "Alt+Enter", "F2", "F5",
    "F11", "Esc", "Shift+Delete", "Cmd+K", "Cmd+Shift+F", "Ctrl+/", "Ctrl+Tab",
]

UI_EN_VERBS = [
    "Open", "Save", "Export", "Import", "Delete", "Remove", "Archive", "Restore",
    "Rename", "Duplicate", "Pin", "Unpin", "Mute", "Unmute", "Sync", "Refresh",
    "Download", "Upload", "Share", "Copy", "Paste", "Move", "Lock", "Unlock",
    "Verify", "Connect", "Disconnect", "Enable", "Disable", "Reset", "Clear",
    "Install", "Update", "Uninstall", "Restart", "Pause", "Resume", "Retry",
    "Approve", "Reject", "Filter", "Sort", "Compress", "Extract", "Preview",
    "Publish", "Discard", "Merge", "Split", "Inspect", "Bookmark", "Subscribe",
]

UI_EN_NOUNS = [
    "workspace", "draft", "backup", "snapshot", "cache", "queue", "history",
    "profile", "passkey", "token", "certificate", "playlist", "album", "invoice",
    "receipt", "attachment", "archive", "notebook", "template", "snippet", "macro",
    "shortcut", "theme", "layout", "sidebar", "toolbar", "filter", "alert",
    "reminder", "schedule", "calendar", "contact", "thread", "channel", "folder",
    "project", "report", "dataset", "webhook", "endpoint", "proxy", "firewall",
    "driver", "plugin", "extension", "session", "device", "account", "comment",
    "bookmark", "download", "upload", "log", "preset", "pipeline", "branch",
]

UI_EN_SETTINGS = [
    "Dark mode", "Auto-save", "Compact view", "Spell check", "Hardware acceleration",
    "Offline mode", "Two-factor auth", "Biometric unlock", "Read receipts",
    "Background sync", "Smart notifications", "Low-power mode", "Data saver",
    "Location access", "Microphone access", "Camera access", "Clipboard access",
    "Auto-updates", "Crash reporting", "Telemetry", "Cloud backup", "Proxy server",
    "DNS over HTTPS", "High contrast", "Reduce motion", "Screen reader mode",
    "Keyboard navigation", "Tab previews", "Split view", "Focus mode", "Quiet hours",
    "Sound effects", "Haptic feedback", "Auto-lock", "Local cache", "Encryption",
]

UI_EN_ERRORS = [
    "not found", "timed out", "is corrupted", "exceeds %d MB", "is read-only",
    "permission denied", "already exists", "failed to verify", "is unsupported",
    "connection lost", "quota exceeded", "invalid format", "requires restart",
    "is temporarily unavailable", "could not be parsed", "missing credentials",
    "rate limit reached", "signature mismatch", "disk full", "out of memory",
]

UI_EN_PERMISSIONS = [
    "Camera", "Microphone", "Location", "Contacts", "Notifications", "Photos",
    "Storage", "Bluetooth", "Calendar", "Clipboard", "Screen recording", "Files",
    "Local network", "USB devices", "Background refresh", "Motion sensors",
]

UI_EN_APPS = [
    "Pan Docs", "Pan Drive", "Pan Sync", "Pan Studio", "Pan Mail", "Pan Notes",
    "Pan Shell", "Pan Guard", "Pan Reader", "Pan Maps", "Pan Cloud", "Pan Vault",
]

UI_EN_STATES = [
    "synced", "pending", "paused", "offline", "encrypted", "archived", "verified",
    "expired", "queued", "completed", "cancelled", "ready", "locked", "hidden",
    "drafted", "scheduled", "updated", "pinned", "muted", "active", "inactive",
]

UI_ZH_MENUS = [
    "文件(&F)", "编辑(&E)", "视图(&V)", "插入(&I)", "格式(&O)", "工具(&T)",
    "窗口(&W)", "帮助(&H)", "导航(&N)", "重构(&R)", "构建(&B)", "运行(&R)",
    "调试(&D)", "终端(&M)", "标签页(&A)", "书签(&K)", "历史记录(&Y)", "工作区(&S)",
    "账户(&U)", "设置(&P)", "扩展(&X)", "导出(&E)", "导入(&I)", "打印(&P)",
    "撤销(&Z)", "重做(&Y)", "查找(&F)", "替换(&H)", "全选(&A)", "缩放(&Z)",
]

UI_ZH_VERBS = [
    "打开", "保存", "导出", "导入", "删除", "移除", "归档", "恢复", "重命名",
    "复制", "置顶", "取消置顶", "静音", "取消静音", "同步", "刷新", "下载",
    "上传", "分享", "移动", "锁定", "解锁", "验证", "连接", "断开", "启用",
    "禁用", "重置", "清空", "安装", "更新", "卸载", "重启", "暂停", "继续",
    "重试", "批准", "拒绝", "筛选", "排序", "压缩", "解压", "预览", "发布",
    "丢弃", "合并", "拆分", "检查", "收藏", "订阅", "备份", "迁移",
]

UI_ZH_NOUNS = [
    "工作区", "草稿", "备份", "快照", "缓存", "队列", "历史记录", "个人资料",
    "通行密钥", "令牌", "证书", "播放列表", "相册", "发票", "回执", "附件",
    "归档文件", "笔记本", "模板", "代码片段", "宏", "快捷键", "主题", "布局",
    "侧边栏", "工具栏", "过滤器", "警报", "提醒", "日程", "日历", "联系人",
    "会话", "频道", "文件夹", "项目", "报表", "数据集", "回调接口", "端点",
    "代理", "防火墙", "驱动", "插件", "扩展", "设备", "账户", "评论", "书签",
    "日志", "预设", "流水线", "分支", "配置项", "索引", "密钥",
]

UI_ZH_SETTINGS = [
    "深色模式", "自动保存", "紧凑视图", "拼写检查", "硬件加速", "离线模式",
    "两步验证", "生物识别解锁", "已读回执", "后台同步", "智能通知", "省电模式",
    "流量节省", "位置访问", "麦克风访问", "相机访问", "剪贴板访问", "自动更新",
    "崩溃报告", "诊断数据", "云端备份", "代理服务器", "安全 DNS", "高对比度",
    "减少动态效果", "屏幕阅读器", "键盘导航", "标签预览", "分屏视图", "专注模式",
    "免打扰时段", "提示音效", "触觉反馈", "自动锁定", "本地缓存", "端到端加密",
]

UI_ZH_ERRORS = [
    "未找到", "已超时", "已损坏", "超过 %d MB", "为只读状态", "权限不足",
    "已存在", "校验失败", "格式不受支持", "连接已断开", "配额已用尽",
    "需要重启应用", "暂时不可用", "无法解析", "缺少凭据", "已触发限流",
    "签名不匹配", "磁盘空间不足", "内存不足", "已被锁定",
]

UI_ZH_PERMISSIONS = [
    "相机", "麦克风", "位置信息", "通讯录", "通知", "照片", "存储空间",
    "蓝牙", "日历", "剪贴板", "屏幕录制", "文件访问", "本地网络", "USB 设备",
    "后台刷新", "运动传感器",
]

UI_ZH_STATES = [
    "已同步", "待处理", "已暂停", "离线", "已加密", "已归档", "已验证",
    "已过期", "排队中", "已完成", "已取消", "就绪", "已锁定", "已隐藏",
    "已计划", "已更新", "已置顶", "已静音", "运行中", "未激活",
]

UI_ZH_APPS = [
    "泛文档", "泛云盘", "泛同步", "泛工坊", "泛邮件", "泛笔记",
    "泛终端", "泛卫士", "泛阅读", "泛地图", "泛云", "泛保险箱",
]


def _gen_ui_en(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    kind = rng.choice([
        "menu", "dialog", "button", "error", "notification",
        "permission", "settings", "shortcut", "status", "tooltip",
    ])
    if kind == "menu":
        menu = rng.choice(UI_EN_MENUS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        verb = rng.choice(UI_EN_VERBS)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"{menu} > {verb} {noun} ({sc})",
            f"{menu} > {verb} {noun}...",
            f"{menu} > {rng.choice(UI_EN_SETTINGS)}",
            f"{verb} &{noun.capitalize()} ({sc})",
            f"{menu} > {verb} {{count}} {noun}s",
        ])
        text = pat
    elif kind == "dialog":
        verb = rng.choice(UI_EN_VERBS)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"{verb} {{filename}}?",
            f"Save changes to {{filename}} before closing?",
            f"Discard {{count}} unsaved {noun}s?",
            f"Overwrite existing {noun} {{filename}}?",
            f"Allow {{username}} to {verb.lower()} this {noun}?",
            f"Remove {{count}} selected {noun}s permanently?",
            f"Restart {rng.choice(UI_EN_APPS)} to apply {noun} changes?",
            f"Reset {rng.choice(UI_EN_SETTINGS).lower()} for {{username}}?",
            f"Move {{filename}} to {noun} archive?",
            f"Sign out {{username}} from all %d devices?",
        ])
        text = pat
    elif kind == "button":
        verb = rng.choice(UI_EN_VERBS)
        noun = rng.choice(UI_EN_NOUNS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        pat = rng.choice([
            f"{verb} {noun}",
            f"{verb} {{count}} {noun}s",
            f"{verb} &all",
            f"{verb} ({sc})",
            f"{verb} now",
            f"{verb} later",
            f"{verb} %s",
            f"Confirm {noun} {verb.lower()}",
            f"Skip {noun}",
            f"Try {verb.lower()} again",
        ])
        text = pat
    elif kind == "error":
        noun = rng.choice(UI_EN_NOUNS)
        err = rng.choice(UI_EN_ERRORS)
        pat = rng.choice([
            f"Error: {noun.capitalize()} {{filename}} {err}.",
            f"Cannot open %s: {err}.",
            f"{noun.capitalize()} sync failed ({err}).",
            f"Upload failed: {{filename}} {err}.",
            f"Invalid {noun} for {{username}}: {err}.",
            f"Failed to save %d {noun}s ({err}).",
            f"Code %d: {noun} {err}.",
        ])
        text = pat
    elif kind == "notification":
        verb = rng.choice(UI_EN_VERBS).lower()
        noun = rng.choice(UI_EN_NOUNS)
        state = rng.choice(UI_EN_STATES)
        pat = rng.choice([
            f"{{username}} shared {{filename}} with you.",
            f"{{count}} {noun}s {state} successfully.",
            f"%d new {noun} alerts for {{username}}.",
            f"Backup {{filename}} {state} at %s.",
            f"Your {noun} is now {state}.",
            f"Unable to {verb} {{count}} {noun}s.",
            f"{rng.choice(UI_EN_APPS)}: %d updates ready.",
            f"Reminder: {verb} {{filename}} today.",
        ])
        text = pat
    elif kind == "permission":
        perm = rng.choice(UI_EN_PERMISSIONS)
        app = rng.choice(UI_EN_APPS)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"Allow {app} to access {perm}?",
            f"{perm} permission required for {noun}.",
            f"Grant {perm} access to {{username}}?",
            f"{perm} access denied. Open Settings.",
            f"Always allow {perm} for {app}",
            f"Ask every time for {perm}",
            f"Only while using {app}: {perm}",
        ])
        text = pat
    elif kind == "settings":
        st = rng.choice(UI_EN_SETTINGS)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"{st}: %s",
            f"Enable {st.lower()} for {noun}s",
            f"Disable {st.lower()} on metered networks",
            f"Auto-clear {noun} after %d days",
            f"Keep {{count}} {noun} backups",
            f"{st} (requires restart)",
            f"Sync {noun}s via {st.lower()}",
        ])
        text = pat
    elif kind == "shortcut":
        sc = rng.choice(UI_EN_SHORTCUTS)
        verb = rng.choice(UI_EN_VERBS)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"Press {sc} to {verb.lower()} {noun}",
            f"{sc}: {verb} {noun}",
            f"Hold {sc} for {noun} preview",
            f"{verb} {{filename}} — {sc}",
        ])
        text = pat
    elif kind == "status":
        state = rng.choice(UI_EN_STATES)
        noun = rng.choice(UI_EN_NOUNS)
        pat = rng.choice([
            f"{noun.capitalize()}: {state} (%d%%)",
            f"{{count}} of %d {noun}s {state}",
            f"{rng.choice(UI_EN_APPS)} is {state}",
            f"Last {noun} sync: %s",
            f"{noun.capitalize()} {state} for {{username}}",
        ])
        text = pat
    else:  # tooltip
        verb = rng.choice(UI_EN_VERBS)
        noun = rng.choice(UI_EN_NOUNS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        pat = rng.choice([
            f"{verb} current {noun} ({sc})",
            f"Click to {verb.lower()} {{filename}}",
            f"Manage {{count}} {noun} items",
            f"View {noun} details for %s",
        ])
        text = pat

    placeholders = re.findall(r"(?:%[sd]|%%|\{[a-z_]+\}|&[A-Za-z]|(?:Ctrl|Alt|Cmd|Shift)\+[A-Za-z0-9/]+)", text)
    return text, {"ui_category": kind, "placeholders": placeholders}


def _gen_ui_zh(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    kind = rng.choice([
        "menu", "dialog", "button", "error", "notification",
        "permission", "settings", "shortcut", "status", "tooltip",
    ])
    if kind == "menu":
        menu = rng.choice(UI_ZH_MENUS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"{menu} > {verb}{noun} ({sc})",
            f"{menu} > {verb}{noun}...",
            f"{menu} > {rng.choice(UI_ZH_SETTINGS)}",
            f"{menu} > {verb} {{count}} 个{noun}",
        ])
    elif kind == "dialog":
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"确定{verb} {{filename}} 吗？",
            f"关闭前是否保存 {{filename}}？",
            f"丢弃 {{count}} 个未保存的{noun}？",
            f"是否覆盖现有{noun} {{filename}}？",
            f"允许 {{username}} {verb}此{noun}？",
            f"永久移除选中的 {{count}} 个{noun}？",
            f"重启{rng.choice(UI_ZH_APPS)}以应用{noun}更改？",
            f"为 {{username}} 重置{rng.choice(UI_ZH_SETTINGS)}？",
            f"将 {{filename}} 移至{noun}归档？",
            f"从全部 %d 台设备退出 {{username}}？",
        ])
    elif kind == "button":
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        text = rng.choice([
            f"{verb}{noun}",
            f"{verb} {{count}} 个{noun}",
            f"{verb}全部",
            f"{verb} ({sc})",
            f"立即{verb}",
            f"稍后{verb}",
            f"{verb} %s",
            f"确认{verb}{noun}",
            f"跳过{noun}",
            f"重试{verb}",
        ])
    elif kind == "error":
        noun = rng.choice(UI_ZH_NOUNS)
        err = rng.choice(UI_ZH_ERRORS)
        text = rng.choice([
            f"错误：{noun} {{filename}} {err}。",
            f"无法打开 %s：{err}。",
            f"{noun}同步失败（{err}）。",
            f"上传失败：{{filename}} {err}。",
            f"{{username}} 的{noun}无效：{err}。",
            f"保存 %d 个{noun}失败（{err}）。",
            f"错误码 %d：{noun}{err}。",
        ])
    elif kind == "notification":
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        state = rng.choice(UI_ZH_STATES)
        text = rng.choice([
            f"{{username}} 与你分享了 {{filename}}。",
            f"{{count}} 个{noun}{state}。",
            f"{{username}} 有 %d 条新{noun}提醒。",
            f"备份 {{filename}} 已于 %s {state}。",
            f"你的{noun}当前{state}。",
            f"无法{verb} {{count}} 个{noun}。",
            f"{rng.choice(UI_ZH_APPS)}：有 %d 项更新。",
            f"提醒：今日需{verb} {{filename}}。",
        ])
    elif kind == "permission":
        perm = rng.choice(UI_ZH_PERMISSIONS)
        app = rng.choice(UI_ZH_APPS)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"允许{app}访问{perm}？",
            f"{noun}功能需要{perm}权限。",
            f"向 {{username}} 授予{perm}权限？",
            f"{perm}权限被拒，请打开设置。",
            f"始终允许{app}使用{perm}",
            f"每次询问{perm}权限",
            f"仅在使用{app}时允许{perm}",
        ])
    elif kind == "settings":
        st = rng.choice(UI_ZH_SETTINGS)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"{st}：%s",
            f"为{noun}启用{st}",
            f"计量网络下禁用{st}",
            f"%d 天后自动清理{noun}",
            f"保留 {{count}} 份{noun}备份",
            f"{st}（需重启）",
            f"通过{st}同步{noun}",
        ])
    elif kind == "shortcut":
        sc = rng.choice(UI_EN_SHORTCUTS)
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"按 {sc} {verb}{noun}",
            f"{sc}：{verb}{noun}",
            f"长按 {sc} 预览{noun}",
            f"{verb} {{filename}} — {sc}",
        ])
    elif kind == "status":
        state = rng.choice(UI_ZH_STATES)
        noun = rng.choice(UI_ZH_NOUNS)
        text = rng.choice([
            f"{noun}：{state}（%d%%）",
            f"{{count}} / %d 个{noun}{state}",
            f"{rng.choice(UI_ZH_APPS)}当前{state}",
            f"上次{noun}同步：%s",
            f"{{username}} 的{noun}{state}",
        ])
    else:  # tooltip
        verb = rng.choice(UI_ZH_VERBS)
        noun = rng.choice(UI_ZH_NOUNS)
        sc = rng.choice(UI_EN_SHORTCUTS)
        text = rng.choice([
            f"{verb}当前{noun} ({sc})",
            f"点击{verb} {{filename}}",
            f"管理 {{count}} 个{noun}",
            f"查看 %s 的{noun}详情",
        ])

    placeholders = re.findall(r"(?:%[sd]|%%|\{[a-z_]+\}|&[A-Za-z]|(?:Ctrl|Alt|Cmd|Shift)\+[A-Za-z0-9/]+)", text)
    return text, {"ui_category": kind, "placeholders": placeholders}


# ---------------------------------------------------------------------------
# Domain 2: Entities / Numbers / Formatting (b580_bucket=32|64)
# ---------------------------------------------------------------------------

_MONTHS_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_SI_UNITS = ["ms", "MiB", "GB/s", "km", "kg"]
_URL_HOSTS = [
    "https://api.northstar.example",
    "https://docs.pan-nmt.example",
    "https://billing.harbor.example",
    "https://status.cobalt.example",
    "https://track.meridian.example",
    "https://portal.veridian.example",
]
_URL_PATHS = [
    "/v2/invoices", "/releases/notes", "/shipments/track", "/metrics/export",
    "/orders/detail", "/billing/summary", "/benchmarks/latency", "/api/status",
]
_COMPANIES_EN = [
    "Northstar Logistics", "Harbor Freight Analytics", "Cobalt Systems",
    "Meridian Biotech", "Veridian Energy", "Redwood Semiconductors",
    "Cedar Cloud Corp", "Solstice Robotics", "Atlas Payments", "Boreal Telecom",
]
_COMPANIES_ZH = [
    "北星物流", "港湾货运科技", "钴石系统", "子午线生物", "翠谷能源",
    "红杉半导体", "雪松云计算", "至日机器人", "寰宇支付", "极光通信",
]
_CITIES_EN = ["Tokyo", "Seattle", "Frankfurt", "London", "Singapore", "Austin", "Zurich", "Osaka"]
_CITIES_ZH = ["东京", "西雅图", "法兰克福", "伦敦", "新加坡", "奥斯汀", "苏黎世", "大阪"]


def _sample_entities(rng: random.Random) -> Dict[str, str]:
    currency_sym = rng.choice(["$", "€", "¥", "£"])
    if currency_sym == "¥":
        amount = f"{currency_sym}{rng.randint(12, 980) * 100:,}"
    else:
        amount = f"{currency_sym}{rng.randint(15, 9999):,}.{rng.randint(0, 99):02d}"
    pct = f"{rng.uniform(0.1, 98.9):.1f}%"
    year = rng.choice([2025, 2026, 2027])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    iso_date = f"{year:04d}-{month:02d}-{day:02d}"
    nat_date_en = f"{_MONTHS_EN[month - 1]} {day}, {year}"
    nat_date_zh = f"{year}年{month}月{day}日"
    unit = rng.choice(_SI_UNITS)
    if unit == "ms":
        si_val = f"{rng.uniform(1.2, 480.0):.1f} ms"
    elif unit == "MiB":
        si_val = f"{rng.randint(64, 4096)} MiB"
    elif unit == "GB/s":
        si_val = f"{rng.uniform(1.5, 95.0):.1f} GB/s"
    elif unit == "km":
        si_val = f"{rng.uniform(2.5, 890.0):.1f} km"
    else:
        si_val = f"{rng.uniform(0.8, 250.0):.2f} kg"
    ver = f"v{rng.randint(1, 5)}.{rng.randint(0, 29)}.{rng.randint(0, 19)}"
    sku = f"SKU-{rng.choice(['AX', 'BN', 'CK', 'DV', 'EL', 'FT', 'GH', 'KM'])}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
    url = f"{rng.choice(_URL_HOSTS)}{rng.choice(_URL_PATHS)}/{rng.randint(1000, 99999)}"
    return {
        "amount": amount,
        "pct": pct,
        "iso_date": iso_date,
        "nat_date_en": nat_date_en,
        "nat_date_zh": nat_date_zh,
        "si_val": si_val,
        "ver": ver,
        "sku": sku,
        "url": url,
    }


def _gen_entities_en(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    sub = rng.choice(["business", "finance", "logistics", "engineering"])
    e = _sample_entities(rng)
    co = rng.choice(_COMPANIES_EN)
    city = rng.choice(_CITIES_EN)

    if sub == "finance":
        tpl = rng.choice([
            f"{co} settled {e['amount']} on {e['iso_date']} (up {e['pct']} YoY); see {e['url']}.",
            f"Invoice for {e['sku']} totals {e['amount']}, due {e['nat_date_en']}, tax rate {e['pct']}.",
            f"Quarterly fee adjusted by {e['pct']} to {e['amount']} effective {e['iso_date']} ({e['ver']}).",
            f"Audit report dated {e['nat_date_en']} recorded {e['amount']} variance ({e['pct']}) at {e['url']}.",
        ])
        must = [e["amount"], e["pct"], e["iso_date"] if e["iso_date"] in tpl else e["nat_date_en"]]
        for k in ("sku", "ver", "url"):
            if e[k] in tpl:
                must.append(e[k])
    elif sub == "logistics":
        tpl = rng.choice([
            f"Shipment {e['sku']} ({e['si_val']}) departed {city} on {e['iso_date']}; track at {e['url']}.",
            f"Carrier billed {e['amount']} for {e['si_val']} express haul arriving {e['nat_date_en']}.",
            f"Route optimization cut {e['sku']} transit by {e['pct']} across {e['si_val']} since {e['iso_date']}.",
            f"Manifest {e['sku']} lists {e['si_val']}, insured value {e['amount']}, ETA {e['nat_date_en']}.",
        ])
        must = [e["sku"]] if e["sku"] in tpl else []
        for k in ("si_val", "amount", "pct", "iso_date", "nat_date_en", "url"):
            if e[k] in tpl:
                must.append(e[k])
    elif sub == "engineering":
        tpl = rng.choice([
            f"Release {e['ver']} cut p95 latency to {e['si_val']} ({e['pct']} faster) on {e['iso_date']}; notes: {e['url']}.",
            f"Node upgrade {e['ver']} handles {e['si_val']} while lowering cost {e['pct']} ({e['amount']}/mo).",
            f"Benchmark on {e['nat_date_en']} logged {e['si_val']} for SKU {e['sku']} running {e['ver']}.",
            f"Patch {e['ver']} fixed a {e['pct']} memory spike ({e['si_val']}); details at {e['url']}.",
        ])
        must = []
        for k in ("ver", "si_val", "pct", "amount", "sku", "iso_date", "nat_date_en", "url"):
            if e[k] in tpl:
                must.append(e[k])
    else:  # business
        tpl = rng.choice([
            f"{co} renewed {e['sku']} at {e['amount']} ({e['pct']} discount) from {e['iso_date']}.",
            f"SLA for {co} ({e['ver']}) guarantees {e['pct']} uptime and {e['si_val']} response; {e['url']}.",
            f"Q{rng.randint(1,4)} order {e['sku']} closed on {e['nat_date_en']} for {e['amount']} in {city}.",
            f"Pricing update {e['ver']} sets {e['sku']} at {e['amount']} ({e['pct']} margin) as of {e['iso_date']}.",
        ])
        must = []
        for k in ("sku", "amount", "pct", "ver", "si_val", "iso_date", "nat_date_en", "url"):
            if e[k] in tpl:
                must.append(e[k])

    return tpl, {"subdomain": sub, "must_preserve": must}


def _gen_entities_zh(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    sub = rng.choice(["business", "finance", "logistics", "engineering"])
    e = _sample_entities(rng)
    co = rng.choice(_COMPANIES_ZH)
    city = rng.choice(_CITIES_ZH)

    if sub == "finance":
        tpl = rng.choice([
            f"{co}于 {e['iso_date']} 结算 {e['amount']}，同比上涨 {e['pct']}，详情见 {e['url']}。",
            f"货号 {e['sku']} 账单金额 {e['amount']}，税率 {e['pct']}，到期日 {e['nat_date_zh']}。",
            f"季度费用自 {e['iso_date']} 起上调 {e['pct']} 至 {e['amount']}（版本 {e['ver']}）。",
            f"{e['nat_date_zh']} 审计报告记录差异 {e['amount']}（占比 {e['pct']}），链接 {e['url']}。",
        ])
    elif sub == "logistics":
        tpl = rng.choice([
            f"运单 {e['sku']}（{e['si_val']}）已于 {e['iso_date']} 从{city}发出，追踪：{e['url']}。",
            f"承运商就 {e['si_val']} 加急运输收费 {e['amount']}，预计 {e['nat_date_zh']} 送达。",
            f"自 {e['iso_date']} 起，{e['sku']} 在 {e['si_val']} 航线耗时下降 {e['pct']}。",
            f"清单 {e['sku']} 标注 {e['si_val']}，保价 {e['amount']}，到达日期 {e['nat_date_zh']}。",
        ])
    elif sub == "engineering":
        tpl = rng.choice([
            f"版本 {e['ver']} 于 {e['iso_date']} 将 P95 延迟降至 {e['si_val']}（提速 {e['pct']}），见 {e['url']}。",
            f"节点升级至 {e['ver']} 后实测达 {e['si_val']}，成本下降 {e['pct']}（{e['amount']}/月）。",
            f"{e['nat_date_zh']} 基准测试显示 {e['sku']} 在 {e['ver']} 下达到 {e['si_val']}。",
            f"补丁 {e['ver']} 修复了 {e['pct']} 内存波动（{e['si_val']}），详情：{e['url']}。",
        ])
    else:  # business
        tpl = rng.choice([
            f"{co}于 {e['iso_date']} 续签 {e['sku']}，总额 {e['amount']}（折扣 {e['pct']}）。",
            f"{co} SLA（{e['ver']}）承诺可用性 {e['pct']} 及 {e['si_val']} 响应，见 {e['url']}。",
            f"{city}第{rng.randint(1,4)}季度订单 {e['sku']} 已于 {e['nat_date_zh']} 成交，金额 {e['amount']}。",
            f"价格表 {e['ver']} 自 {e['iso_date']} 起将 {e['sku']} 定为 {e['amount']}（毛利 {e['pct']}）。",
        ])

    must = []
    for k in ("amount", "pct", "si_val", "ver", "sku", "iso_date", "nat_date_zh", "url"):
        if e[k] in tpl:
            must.append(e[k])
    return tpl, {"subdomain": sub, "must_preserve": must}


# ---------------------------------------------------------------------------
# Domain 3: Modern Conversational / Spoken Dialogue (b580_bucket=32)
# ---------------------------------------------------------------------------

_DLG_EN = {
    "workplace": (
        ["Quick question —", "Heads up,", "By the way,", "Before I forget,", "Just checking,", "Hey team,"],
        [
            "can we push the standup back fifteen minutes",
            "did the latest build pass the staging checks",
            "I left two comments on the design doc",
            "we should loop in infra before deploying tonight",
            "let's trim the deck down to ten slides",
            "I can take the follow-up notes after the call",
            "the client asked for a quick demo tomorrow",
            "mind sharing the updated timeline link",
        ],
        ["so everyone can join?", "when you get a minute?", "before noon?", "thanks!", "if that works.", "sound good?", "just to be safe."],
    ),
    "tech_support": (
        ["Sorry to bother you,", "Hey,", "Hi there,", "Quick thing,", "Hmm,"],
        [
            "the app keeps logging me out after sleep",
            "my audio cuts out whenever I share my screen",
            "the dark theme toggle stopped saving my choice",
            "I cleared the cache but the error still pops up",
            "two-factor codes are arriving really late today",
            "the desktop sync stuck at ninety percent",
            "my keyboard shortcuts stopped working after updating",
        ],
        ["any idea why?", "can you check my account?", "is there a workaround?", "should I reinstall?", "happening on Chrome too."],
    ),
    "travel": (
        ["Excuse me,", "Just wondering,", "Hey,", "Quick question —"],
        [
            "which platform does the airport express leave from",
            "we might miss the last train if dinner runs late",
            "could you hold our bags until check-in at three",
            "is the window seat still free on the early flight",
            "the subway transfer was way smoother than I expected",
            "let's grab a cab since it started pouring",
            "do we need to print the boarding pass anymore",
        ],
        ["thanks a lot!", "just to plan ahead.", "right now?", "if possible.", "otherwise we'll walk."],
    ),
    "daily_life": (
        ["Honestly,", "Oh nice,", "By the way,", "Wait,", "You know what,"],
        [
            "I forgot to pick up oat milk on the way home",
            "that new coffee shop down the street is actually great",
            "I slept through my first alarm this morning",
            "the weather is finally cool enough for a run",
            "let's just cook something simple tonight",
            "I should really water the balcony plants later",
            "my weekend plans just opened up completely",
        ],
        ["want anything else?", "we should go sometime.", "never doing that again.", "feels so much better.", "what do you think?"],
    ),
    "shopping": (
        ["Hey,", "Excuse me,", "Quick question —", "Just checking,"],
        [
            "do you have this jacket in a medium",
            "can I swap these shoes for a half size larger",
            "is this warranty good for international trips",
            "the promo code didn't apply at checkout",
            "does the express shipping arrive before Friday",
            "I'm comparing the matte and glossy finishes",
            "are refills sold separately for this bottle",
        ],
        ["appreciate it.", "no rush at all.", "before I check out.", "just wondering.", "thanks!"],
    ),
    "scheduling": (
        ["Hey,", "Quick update,", "Sorry,", "Just checking —"],
        [
            "Thursday afternoon is wide open on my end",
            "can we bump coffee to next Tuesday morning",
            "I'm stuck in traffic so I'll be ten minutes late",
            "let's lock in two o'clock if the room is free",
            "I have a hard stop at half past four",
            "would a quick twenty-minute call work better",
            "Friday works if we wrap up before lunch",
        ],
        ["does that fit your schedule?", "I'll send the invite.", "sorry for the hassle!", "let me know.", "works for me."],
    ),
}

_DLG_ZH = {
    "workplace": (
        ["问一下，", "顺便说一句，", "对了，", "提醒一下，", "跟大家同步下，", "先确认下，"],
        [
            "今天站会能不能往后挪十五分钟",
            "刚才那个版本在预发环境跑通了吗",
            "我在设计文档里留了两条修改建议",
            "今晚发布前最好拉上运维一起看看",
            "这份汇报材料咱们精简到十页吧",
            "会后的待办纪要我来整理发送",
            "客户想明天上午看个快速演示",
            "麻烦把最新排期链接发群里一下",
        ],
        ["方便的话看一眼。", "行不行？", "中午之前搞定。", "辛苦啦！", "稳妥起见。", "没问题吧？"],
    ),
    "tech_support": (
        ["不好意思打扰下，", "你好，", "问个小问题，", "哎，", "求助一下，"],
        [
            "电脑休眠醒来后软件老是自动退出登录",
            "一共享屏幕我的麦克风声音就断断续续",
            "深色模式的开关切换后刷新又不保存了",
            "我已经清过缓存但报错提示还是弹出来",
            "今天两步验证短信收得特别慢",
            "桌面端同步一直卡在百分之九十",
            "更新完以后快捷键好像全失灵了",
        ],
        ["知道怎么回事吗？", "能帮我查下吗？", "有没有临时办法？", "需要重装吗？", "急着用呢。"],
    ),
    "travel": (
        ["请问一下，", "顺便问下，", "嘿，", "不好意思，"],
        [
            "机场快线是从哪个站台发车的",
            "晚饭吃太久的话可能赶不上末班地铁",
            "下午三点入住前能先寄存行李吗",
            "早班机靠窗的座位还能选吗",
            "刚才换乘比我想象中顺畅多了",
            "外面突然下大雨要不咱们打车吧",
            "现在还需不需要提前打印登机牌",
        ],
        ["多谢啦！", "我好提前安排。", "方便吗？", "不然就走过去。", "挺着急的。"],
    ),
    "daily_life": (
        ["说真的，", "对了，", "哎呀，", "其实，", "差点忘了，"],
        [
            "回家的路上忘记买燕麦奶了",
            "街角新开那家咖啡馆味道还挺不错",
            "早上第一个闹钟响的时候我完全没听见",
            "今天天气终于凉快下来适合去跑步了",
            "晚上懒得折腾咱们随便做点面吃吧",
            "阳台那几盆花待会儿记得浇点水",
            "这周末的安排突然全空出来了",
        ],
        ["你觉得呢？", "下次一起去呗。", "再也不熬夜了。", "心情好多了。", "还需要带点啥吗？"],
    ),
    "shopping": (
        ["你好，", "请问，", "顺便问下，", "不好意思，"],
        [
            "这件外套还有中码的现货吗",
            "这双鞋能不能换大半码的",
            "这个延保在国外出差也能用吗",
            "结账的时候优惠码好像没生效",
            "加急配送能不能在周五之前送到",
            "我还在纠结买哑光款还是亮面款",
            "这个水杯的替换吸管是单独卖的吗",
        ],
        ["谢啦！", "不着急。", "下单前确认下。", "帮我看看吧。", "麻烦了。"],
    ),
    "scheduling": (
        ["嘿，", "同步一下，", "不好意思，", "确认下时间，"],
        [
            "我周四下午目前完全有空",
            "喝咖啡能不能改到下周二上午",
            "路上有点堵我大概晚十分钟到",
            "如果会议室空着就定两点吧",
            "我四点半准时得赶去下一个会",
            "改成二十分钟的快速电话会不会更好",
            "只要午饭前结束周五我也行",
        ],
        ["你看方便吗？", "我等下发日程邀请。", "实在抱歉！", "回我一声哈。", "我这边没问题。"],
    ),
}


def _gen_dialogue(rng: random.Random, lang: str) -> Tuple[str, Dict[str, Any]]:
    bank = _DLG_EN if lang == "en" else _DLG_ZH
    scenario = rng.choice(list(bank.keys()))
    openers, cores, closers = bank[scenario]
    op = rng.choice(openers)
    core = rng.choice(cores)
    cl = rng.choice(closers)
    if lang == "en":
        sep = rng.choice([", ", " — "])
        text = f"{op} {core}{sep}{cl}"
        text = re.sub(r"\s+", " ", text).strip()
        if text[-1] not in ".!?":
            text += "."
    else:
        sep = rng.choice(["，", ""]) if not cl.startswith(("，", "。")) else ""
        text = f"{op}{core}{sep}{cl}"
    return text, {"scenario": scenario, "register": "spoken_modern"}


# ---------------------------------------------------------------------------
# Domain 4: Technical / API / Cloud Docs (b580_bucket=64)
# ---------------------------------------------------------------------------

_TECH_FLAGS = ["--workers", "--batch-size", "--timeout", "--max-retries", "--output-dir", "--dry-run", "--config", "--format", "--profile", "--checkpoint"]
_TECH_COMPONENTS_EN = ["gRPC gateway", "inference worker", "token bucket limiter", "object store client", "schema validator", "scheduler daemon", "WAL compactor", "metrics exporter", "model router", "KV cache manager"]
_TECH_COMPONENTS_ZH = ["gRPC 网关", "推理工作进程", "令牌桶限流器", "对象存储客户端", "模式校验器", "调度守护进程", "预写日志压缩器", "指标导出器", "模型路由器", "KV 缓存管理器"]
_TECH_CODES = ["400 Bad Request", "401 Unauthorized", "403 Forbidden", "404 Not Found", "408 Request Timeout", "429 Too Many Requests", "500 Internal Server Error", "502 Bad Gateway", "503 Service Unavailable", "504 Gateway Timeout"]
_TECH_SUBTOPICS = ["cli", "api_error", "deployment", "ml_infra", "observability", "storage", "networking", "security"]


def _gen_tech_en(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    sub = rng.choice(_TECH_SUBTOPICS)
    comp = rng.choice(_TECH_COMPONENTS_EN)
    flag = rng.choice(_TECH_FLAGS)
    code = rng.choice(_TECH_CODES)
    ver = f"v{rng.randint(1,4)}.{rng.randint(0,15)}.{rng.randint(0,9)}"
    ms = rng.choice([25, 50, 100, 250, 500, 1000, 2000])
    num = rng.choice([2, 4, 8, 16, 32, 64, 128, 256])

    if sub == "cli":
        text = f"Pass `{flag}={num}` to the {comp} CLI ({ver}) to cap concurrency and avoid OOM during batch ingestion."
    elif sub == "api_error":
        text = f"When the {comp} returns `{code}`, retry with exponential backoff starting at {ms}ms and attach the request trace ID."
    elif sub == "deployment":
        text = f"Deploy {comp} {ver} with rolling health probes and drain active connections for {ms}ms before pod termination."
    elif sub == "ml_infra":
        text = f"Bucket sequences to {num} tokens in the {comp} ({ver}) to reduce padding waste and stabilize accelerator throughput."
    elif sub == "observability":
        text = f"Export p95 latency and queue depth histograms from {comp} every {ms}ms so autoscalers react before saturation."
    elif sub == "storage":
        text = f"Enable checksum verification on the {comp} (`{flag}`) so partial shards from {ver} are quarantined before training."
    elif sub == "networking":
        text = f"Set HTTP/2 keepalive on the {comp} to {ms}ms and handle `{code}` responses with circuit breaking after {num} failures."
    else:  # security
        text = f"Rotate mTLS certificates for the {comp} every {num} days and reject `{code}` callers missing signed workload identity."

    return text, {"subtopic": sub, "version": ver}


def _gen_tech_zh(rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    sub = rng.choice(_TECH_SUBTOPICS)
    comp = rng.choice(_TECH_COMPONENTS_ZH)
    flag = rng.choice(_TECH_FLAGS)
    code = rng.choice(_TECH_CODES)
    ver = f"v{rng.randint(1,4)}.{rng.randint(0,15)}.{rng.randint(0,9)}"
    ms = rng.choice([25, 50, 100, 250, 500, 1000, 2000])
    num = rng.choice([2, 4, 8, 16, 32, 64, 128, 256])

    if sub == "cli":
        text = f"向{comp}命令行传入 `{flag}={num}`（{ver}），用于限制并发度并在批量导入期间避免内存溢出。"
    elif sub == "api_error":
        text = f"当{comp}返回 `{code}` 时，请从 {ms}ms 起执行指数退避重试，并在日志中附带请求追踪 ID。"
    elif sub == "deployment":
        text = f"滚动部署{comp} {ver} 时应配置健康探针，并在终止容器前预留 {ms}ms 排空活跃连接。"
    elif sub == "ml_infra":
        text = f"在{comp}（{ver}）中将序列按 {num} 个 token 分桶，可显著减少填充开销并稳定加速器吞吐量。"
    elif sub == "observability":
        text = f"每 {ms}ms 从{comp}导出 P95 延迟与队列深度直方图，确保自动扩缩容在服务饱和前及时触发。"
    elif sub == "storage":
        text = f"在{comp}中启用校验和验证（`{flag}`），以便在训练前自动隔离来自 {ver} 的损坏分片。"
    elif sub == "networking":
        text = f"将{comp}的 HTTP/2 保活间隔设为 {ms}ms，并在连续 {num} 次 `{code}` 响应后触发熔断保护。"
    else:  # security
        text = f"每 {num} 天轮换{comp}的 mTLS 证书，并直接拒绝缺少有效签名工作负载身份的 `{code}` 调用。"

    return text, {"subtopic": sub, "version": ver}


# ---------------------------------------------------------------------------
# Multi-process worker function
# ---------------------------------------------------------------------------

def _generate_chunk_worker(
    domain: str,
    count: int,
    worker_seed: int,
    chunk_id: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(worker_seed)
    rows: List[Dict[str, Any]] = []
    seen_local: Set[str] = set()
    # Oversample attempts to satisfy uniqueness within each worker chunk
    max_attempts = max(count * 8, 500)
    attempts = 0

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        lang = "en" if (attempts % 2 == 1) else "zh"

        if domain == "ui":
            text, meta = _gen_ui_en(rng) if lang == "en" else _gen_ui_zh(rng)
            toks = estimate_tokens(text, lang)
            if toks > 16:
                continue
            bucket = 32
        elif domain == "entities":
            text, meta = _gen_entities_en(rng) if lang == "en" else _gen_entities_zh(rng)
            toks = estimate_tokens(text, lang)
            bucket = 32 if toks <= 32 else 64
        elif domain == "dialogue":
            text, meta = _gen_dialogue(rng, lang)
            toks = estimate_tokens(text, lang)
            if toks > 32:
                continue
            bucket = 32
        elif domain == "tech":
            text, meta = _gen_tech_en(rng) if lang == "en" else _gen_tech_zh(rng)
            toks = estimate_tokens(text, lang)
            bucket = 64
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        if text in seen_local:
            continue
        seen_local.add(text)
        meta = dict(meta)
        meta["est_tokens"] = toks
        meta["chunk_id"] = chunk_id
        rows.append(make_row(src=text, lang=lang, domain=domain, b580_bucket=bucket, meta=meta))

    return rows


def generate_all_domains_multiprocess(
    domain_counts: Dict[str, int],
    workers: int,
    base_seed: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """Generate unique seed rows across domains using ProcessPoolExecutor."""
    t0 = time.perf_counter()
    tasks: List[Tuple[str, int, int, int]] = []
    chunk_id = 0

    for domain, target in domain_counts.items():
        if target <= 0:
            continue
        # Oversample slightly at chunk level so global dedup still hits target
        n_chunks = max(1, min(workers * 2, max(1, target // 150)))
        per_chunk = (target + n_chunks - 1) // n_chunks
        for i in range(n_chunks):
            chunk_seed = base_seed + chunk_id * 10007 + i * 31
            tasks.append((domain, int(per_chunk * 1.15) + 10, chunk_seed, chunk_id))
            chunk_id += 1

    per_domain_rows: Dict[str, List[Dict[str, Any]]] = {d: [] for d in domain_counts}
    global_hashes: Set[str] = set()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_generate_chunk_worker, d, c, s, cid)
            for (d, c, s, cid) in tasks
        ]
        for fut in as_completed(futures):
            chunk_rows = fut.result()
            for row in chunk_rows:
                domain = row["domain"]
                if len(per_domain_rows[domain]) >= domain_counts[domain]:
                    continue
                h = sha256_text(row["src"])
                if h in global_hashes:
                    continue
                global_hashes.add(h)
                per_domain_rows[domain].append(row)

    # Deterministic top-up if any domain fell slightly short after global dedup
    topup_seed = base_seed + 999991
    for domain, target in domain_counts.items():
        deficit = target - len(per_domain_rows[domain])
        if deficit > 0:
            extra = _generate_chunk_worker(domain, deficit * 2, topup_seed, -1)
            topup_seed += 1337
            for row in extra:
                if len(per_domain_rows[domain]) >= target:
                    break
                h = sha256_text(row["src"])
                if h in global_hashes:
                    continue
                global_hashes.add(h)
                per_domain_rows[domain].append(row)

    all_rows: List[Dict[str, Any]] = []
    for domain in domain_counts:
        all_rows.extend(per_domain_rows[domain])

    elapsed = time.perf_counter() - t0
    return all_rows, elapsed


# ---------------------------------------------------------------------------
# Stress-Eval Hash-Disjoint Splitter (Slices A & C)
# ---------------------------------------------------------------------------

def split_stress_eval(
    rows: Sequence[Dict[str, Any]],
    slice_a_count: int = 500,
    slice_c_count: int = 500,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Split held-out Stress Slice A (ui) and Slice C (entities) with 0 SHA-256 overlap."""
    rng = random.Random(seed + 777)

    ui_en = [r for r in rows if r["domain"] == "ui" and r["lang"] == "en"]
    ui_zh = [r for r in rows if r["domain"] == "ui" and r["lang"] == "zh"]
    ent_en = [r for r in rows if r["domain"] == "entities" and r["lang"] == "en"]
    ent_zh = [r for r in rows if r["domain"] == "entities" and r["lang"] == "zh"]

    for pool in (ui_en, ui_zh, ent_en, ent_zh):
        rng.shuffle(pool)

    def _take_balanced(pool_en: List[Dict[str, Any]], pool_zh: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        half = n // 2
        picked = pool_en[:half] + pool_zh[: n - half]
        if len(picked) < n:
            rem = pool_en[half:] + pool_zh[n - half :]
            picked.extend(rem[: n - len(picked)])
        return picked

    slice_a = _take_balanced(ui_en, ui_zh, slice_a_count)
    slice_c = _take_balanced(ent_en, ent_zh, slice_c_count)

    slice_a_hashes = {sha256_text(r["src"]) for r in slice_a}
    slice_c_hashes = {sha256_text(r["src"]) for r in slice_c}
    eval_hashes = slice_a_hashes | slice_c_hashes

    train_rows = [r for r in rows if sha256_text(r["src"]) not in eval_hashes]
    train_hashes = {sha256_text(r["src"]) for r in train_rows}

    overlap_train_a = len(train_hashes & slice_a_hashes)
    overlap_train_c = len(train_hashes & slice_c_hashes)
    overlap_a_c = len(slice_a_hashes & slice_c_hashes)

    if overlap_train_a or overlap_train_c or overlap_a_c:
        raise RuntimeError(
            f"Hash overlap detected! train∩A={overlap_train_a}, train∩C={overlap_train_c}, A∩C={overlap_a_c}"
        )

    audit = {
        "train_count": len(train_rows),
        "slice_a_ui_count": len(slice_a),
        "slice_c_entities_count": len(slice_c),
        "sha256_overlap_train_vs_slice_a": overlap_train_a,
        "sha256_overlap_train_vs_slice_c": overlap_train_c,
        "sha256_overlap_slice_a_vs_slice_c": overlap_a_c,
    }
    return train_rows, slice_a, slice_c, audit


# ---------------------------------------------------------------------------
# Optional LLM Expansion Prompt Exporter (for dialogue domain)
# ---------------------------------------------------------------------------

def export_llm_dialogue_prompts(out_path: Path, batches: int = 12) -> int:
    """Emit clean prompt JSONL batches for optional zero-attribution LLM dialogue expansion."""
    scenarios = list(_DLG_EN.keys())
    records: List[Dict[str, Any]] = []
    for i in range(batches):
        scenario = scenarios[i % len(scenarios)]
        lang = "en" if (i % 2 == 0) else "zh"
        prompt = (
            f"Generate 25 completely original, natural modern spoken {lang.upper()} utterances "
            f"for the '{scenario}' scenario (max 24 tokens each, no copyrighted quotes, "
            f"no brand names requiring attribution). Return one utterance per line."
        )
        records.append({
            "batch_id": i + 1,
            "domain": "dialogue",
            "lang": lang,
            "scenario": scenario,
            "target_bucket": 32,
            "license_output": "self_synthesized",
            "prompt": prompt,
        })
    write_jsonl(out_path, records)
    return len(records)


# ---------------------------------------------------------------------------
# Public Domain Streaming Adapter
# ---------------------------------------------------------------------------

def list_pd_sources() -> None:
    print("Pan NMT Verified Public Domain Source Registry (Zero-Attribution):")
    print("-" * 80)
    for key, entry in PD_SOURCE_REGISTRY.items():
        print(f"• {key}")
        print(f"  Location : {entry['location']}")
        print(f"  License  : {entry['license']}")
        print(f"  Kind     : {entry['kind']} | Languages: {', '.join(entry['lang'])}")
        if entry.get("requires_row_filter"):
            print(f"  Filter   : {entry['filter_policy']}")
        print(f"  Notes    : {entry['notes']}")


def fetch_pd_source(source_name: str, out_dir: Path, limit: int = 1000) -> int:
    if source_name not in PD_SOURCE_REGISTRY:
        print(f"Error: Unknown PD source '{source_name}'. Run --list_pd_sources to inspect valid keys.", file=sys.stderr)
        return 2

    entry = PD_SOURCE_REGISTRY[source_name]
    print(f"PD Source: {source_name}")
    print(f"  Location: {entry['location']}")
    print(f"  License : {entry['license']}")

    if entry["kind"] != "huggingface":
        print(
            f"Note: '{source_name}' is a {entry['kind']} source ({entry['location']}), not a direct Hugging Face stream. "
            "Use the official portal/archive download flow with provenance logging."
        )
        return 0

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print(
            "Graceful fallback: the Python 'datasets' package is not installed in this environment.\n"
            f"To stream '{entry['location']}' directly, install it with: pip install datasets\n"
            "No files were modified."
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"pd_{source_name}.jsonl"
    kept = 0
    rejected = 0

    ds = load_dataset(entry["location"], split="train", streaming=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in ds:
            if kept >= limit:
                break
            if entry.get("requires_row_filter"):
                ok, reason = is_pd_or_cc0_row(row)
                if not ok:
                    rejected += 1
                    continue
            else:
                reason = "registry_verified_pd"

            text = row.get("text") or row.get("content") or ""
            if not isinstance(text, str) or not text.strip():
                continue
            out_row = {
                "src": text.strip(),
                "lang": row.get("lang") or row.get("language") or entry["lang"][0],
                "domain": entry["domains"][0],
                "license": entry["license"],
                "b580_bucket": assign_b580_bucket(estimate_tokens(text, "en")),
                "meta": {"source": source_name, "license_check": reason},
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Wrote {kept} verified rows to {out_path} (rejected non-PD/CC0: {rejected}).")
    return 0


# ---------------------------------------------------------------------------
# IO & Reporting
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_domain = Counter(r["domain"] for r in rows)
    by_lang = Counter(r["lang"] for r in rows)
    by_bucket = Counter(str(r["b580_bucket"]) for r in rows)
    by_license = Counter(r["license"] for r in rows)
    return {
        "total_rows": len(rows),
        "by_domain": dict(sorted(by_domain.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "by_b580_bucket": dict(sorted(by_bucket.items(), key=lambda kv: int(kv[0]))),
        "by_license": dict(sorted(by_license.items())),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pan NMT multi-process zero-attribution seed corpus generator & PD source orchestrator."
    )
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1), help="Number of worker processes.")
    p.add_argument("--out_dir", type=str, default="./seed_corpus_out", help="Output directory for JSONL files.")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    p.add_argument("--mvp_smoke", action="store_true", help="Generate fast smoke batch (>= 5,000 unique seeds).")
    p.add_argument("--ui_count", type=int, default=12000, help="Target unique count for ui domain.")
    p.add_argument("--entities_count", type=int, default=4000, help="Target unique count for entities domain.")
    p.add_argument("--dialogue_count", type=int, default=4000, help="Target unique count for dialogue domain.")
    p.add_argument("--tech_count", type=int, default=4000, help="Target unique count for tech domain.")
    p.add_argument("--split_stress_eval", action="store_true", help="Split out hash-disjoint Stress Slices A (ui) and C (entities).")
    p.add_argument("--stress_slice_a_count", type=int, default=500, help="Rows for Stress Slice A (ui).")
    p.add_argument("--stress_slice_c_count", type=int, default=500, help="Rows for Stress Slice C (entities).")
    p.add_argument("--export_llm_prompts", action="store_true", help="Export LLM prompt JSONL batches for dialogue seed expansion.")
    p.add_argument("--llm_prompt_batches", type=int, default=12, help="Number of dialogue prompt batches to emit.")
    p.add_argument("--list_pd_sources", action="store_true", help="List verified Public Domain source registry and exit.")
    p.add_argument("--fetch_pd", type=str, default=None, help="Stream/fetch a Public Domain source by registry key.")
    p.add_argument("--fetch_pd_limit", type=int, default=1000, help="Max rows to stream when using --fetch_pd.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.list_pd_sources:
        list_pd_sources()
        return 0

    if args.fetch_pd:
        return fetch_pd_source(args.fetch_pd, out_dir, limit=args.fetch_pd_limit)

    if args.mvp_smoke:
        domain_counts = {
            "ui": 2500,
            "entities": 2000,
            "dialogue": 1500,
            "tech": 1500,
        }
    else:
        domain_counts = {
            "ui": args.ui_count,
            "entities": args.entities_count,
            "dialogue": args.dialogue_count,
            "tech": args.tech_count,
        }

    workers = max(1, args.workers)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, elapsed = generate_all_domains_multiprocess(
        domain_counts=domain_counts,
        workers=workers,
        base_seed=args.seed,
    )

    unique_hashes = {sha256_text(r["src"]) for r in rows}
    if len(unique_hashes) != len(rows):
        raise RuntimeError("Duplicate SHA-256 hash found in generated seed pool!")

    throughput = len(rows) / max(elapsed, 1e-6)
    summary = summarize_rows(rows)

    manifest: Dict[str, Any] = {
        "workers": workers,
        "seed": args.seed,
        "mvp_smoke": args.mvp_smoke,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_rows_per_sec": round(throughput, 1),
        "all_seeds_summary": summary,
    }

    if args.split_stress_eval:
        train_rows, slice_a, slice_c, split_audit = split_stress_eval(
            rows,
            slice_a_count=args.stress_slice_a_count,
            slice_c_count=args.stress_slice_c_count,
            seed=args.seed,
        )
        write_jsonl(out_dir / "train_seeds.jsonl", train_rows)
        write_jsonl(out_dir / "eval_stress_slice_a_ui.jsonl", slice_a)
        write_jsonl(out_dir / "eval_stress_slice_c_entities.jsonl", slice_c)
        manifest["split_audit"] = split_audit
        manifest["train_summary"] = summarize_rows(train_rows)
    else:
        write_jsonl(out_dir / "train_seeds.jsonl", rows)

    if args.export_llm_prompts:
        prompt_count = export_llm_dialogue_prompts(
            out_dir / "llm_expansion_prompts.jsonl",
            batches=args.llm_prompt_batches,
        )
        manifest["llm_prompt_batches_exported"] = prompt_count

    write_jsonl_path = out_dir / "manifest.json"
    write_jsonl_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
