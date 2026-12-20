#!/usr/bin/env python3
"""Multi-process zero-attribution aligned bilingual EN<->ZH dataset generator for Pan NMT.

Produces the 46,000-pair self-synthesized portion of Pan NMT's 100k MVP dataset
plus hash-disjoint held-out Stress Slices A (ui) and C (entities):
  - synth_bilingual_46k.jsonl          (46,000 passing pairs: 10k ui + 8k entities + 14k dialogue + 14k tech)
  - eval_stress_slice_a_ui.jsonl       (500 held-out passing ui pairs, <=16 est tokens, b580_bucket=32)
  - eval_stress_slice_c_entities.jsonl (500 held-out passing entities pairs, b580_bucket=32|64)

Every row is 100% self-synthesized (license="self_synthesized") with zero external attribution
and verified through distill_pipeline.HeuristicFilter(FilterConfig(check_must_preserve=True)).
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

# Import reference Q12 HeuristicFilter from distill_pipeline.py
PAN_REPO_DIR = Path("/working_dir/c_2d0cecc2fe0a6b2f/artifacts/file_generation/ttl=63d/intermediate/pan_repo")
if str(PAN_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(PAN_REPO_DIR))

from distill_pipeline import FilterConfig, HeuristicFilter  # noqa: E402

# ---------------------------------------------------------------------------
# Token estimation, hashing, row construction
# ---------------------------------------------------------------------------

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_UI_PLACEHOLDER_RE = re.compile(
    r"(?:%[sd]|%%|\{[a-z_]+\}|&[A-Za-z]|(?:Ctrl|Alt|Cmd|Shift)\+[A-Za-z0-9/]+)"
)


def estimate_tokens(text: str, lang: str) -> int:
    """Fast deterministic token estimator matching generate_seed_corpus.py."""
    if lang == "zh":
        cjk = len(_CJK_CHAR_RE.findall(text))
        non_cjk = _CJK_CHAR_RE.sub(" ", text)
        latin_words = re.findall(r"[A-Za-z0-9_%{}&+\-.:/]+", non_cjk)
        punct = len(re.findall(r"[，。！？；：、“”‘’（）《》【】—…,.!?;:()\[\]]", non_cjk))
        return max(1, cjk + len(latin_words) + (punct + 1) // 2)
    return max(1, len(_EN_TOKEN_RE.findall(text)))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def make_bilingual_row(
    src: str,
    tgt: str,
    domain: str,
    b580_bucket: int,
    must_preserve: List[str],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"must_preserve": must_preserve}
    if extra_meta:
        meta.update(extra_meta)
    return {
        "src": src,
        "tgt": tgt,
        "domain": domain,
        "license": "self_synthesized",
        "b580_bucket": b580_bucket,
        "meta": meta,
    }


def _dedup_preserve(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in items:
        s = str(x).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Domain 1: UI / App Strings (<= 16 est tokens, b580_bucket=32)
# ---------------------------------------------------------------------------

UI_MENUS: List[Tuple[str, str]] = [
    ("&File", "文件(&F)"),
    ("&Edit", "编辑(&E)"),
    ("&View", "视图(&V)"),
    ("&Insert", "插入(&I)"),
    ("&Format", "格式(&F)"),
    ("&Tools", "工具(&T)"),
    ("&Window", "窗口(&W)"),
    ("&Help", "帮助(&H)"),
    ("&Navigate", "导航(&N)"),
    ("&Refactor", "重构(&R)"),
    ("&Build", "构建(&B)"),
    ("&Run", "运行(&R)"),
    ("&Debug", "调试(&D)"),
    ("&Terminal", "终端(&T)"),
    ("&Tabs", "标签页(&T)"),
    ("&Bookmarks", "书签(&B)"),
    ("&History", "历史(&H)"),
    ("&Workspace", "工作区(&W)"),
    ("&Account", "账户(&A)"),
    ("&Settings", "设置(&S)"),
    ("&Extensions", "扩展(&E)"),
    ("&Export", "导出(&E)"),
    ("&Import", "导入(&I)"),
    ("&Share", "分享(&S)"),
    ("&Print", "打印(&P)"),
    ("&Undo", "撤销(&U)"),
    ("&Redo", "重做(&R)"),
    ("&Find", "查找(&F)"),
    ("&Replace", "替换(&R)"),
    ("&Zoom", "缩放(&Z)"),
]

UI_SHORTCUTS: List[str] = [
    "Ctrl+S", "Ctrl+Shift+S", "Ctrl+O", "Ctrl+N", "Ctrl+W", "Ctrl+Q", "Ctrl+P",
    "Ctrl+Shift+P", "Ctrl+F", "Ctrl+H", "Ctrl+Z", "Ctrl+Y", "Ctrl+C", "Ctrl+V",
    "Ctrl+X", "Ctrl+A", "Ctrl+K", "Ctrl+Enter", "Alt+F4", "Alt+Enter", "F2", "F5",
    "F11", "Esc", "Shift+Delete", "Cmd+K", "Cmd+Shift+F", "Ctrl+/", "Ctrl+Tab", "Ctrl+R",
]

# (en_verb, zh_verb)
UI_VERBS: List[Tuple[str, str]] = [
    ("Open", "打开"), ("Save", "保存"), ("Export", "导出"), ("Import", "导入"),
    ("Delete", "删除"), ("Remove", "移除"), ("Archive", "归档"), ("Restore", "恢复"),
    ("Rename", "重命名"), ("Duplicate", "复制"), ("Pin", "置顶"), ("Unpin", "取消置顶"),
    ("Mute", "静音"), ("Unmute", "取消静音"), ("Sync", "同步"), ("Refresh", "刷新"),
    ("Download", "下载"), ("Upload", "上传"), ("Share", "分享"), ("Copy", "拷贝"),
    ("Paste", "粘贴"), ("Move", "移动"), ("Lock", "锁定"), ("Unlock", "解锁"),
    ("Verify", "验证"), ("Connect", "连接"), ("Disconnect", "断开"), ("Enable", "启用"),
    ("Disable", "禁用"), ("Reset", "重置"), ("Clear", "清空"), ("Install", "安装"),
    ("Update", "更新"), ("Uninstall", "卸载"), ("Restart", "重启"), ("Pause", "暂停"),
    ("Resume", "继续"), ("Retry", "重试"), ("Approve", "批准"), ("Reject", "拒绝"),
    ("Filter", "筛选"), ("Sort", "排序"), ("Compress", "压缩"), ("Extract", "解压"),
    ("Preview", "预览"), ("Publish", "发布"), ("Discard", "丢弃"), ("Merge", "合并"),
    ("Split", "拆分"), ("Inspect", "检查"), ("Bookmark", "收藏"), ("Subscribe", "订阅"),
    ("Backup", "备份"), ("Migrate", "迁移"), ("Star", "星标"), ("Hide", "隐藏"),
    ("Show", "显示"), ("Pinch", "缩放"), ("Attach", "附加"), ("Detach", "分离"),
]

# (en_sg, en_pl, zh_noun, zh_clf)
UI_NOUNS: List[Tuple[str, str, str, str]] = [
    ("workspace", "workspaces", "工作区", "个"),
    ("draft", "drafts", "草稿", "份"),
    ("backup", "backups", "备份", "份"),
    ("snapshot", "snapshots", "快照", "个"),
    ("cache", "caches", "缓存", "项"),
    ("queue", "queues", "队列", "个"),
    ("profile", "profiles", "配置", "份"),
    ("passkey", "passkeys", "密钥", "个"),
    ("token", "tokens", "令牌", "个"),
    ("cert", "certs", "证书", "张"),
    ("playlist", "playlists", "歌单", "个"),
    ("album", "albums", "相册", "个"),
    ("invoice", "invoices", "发票", "张"),
    ("receipt", "receipts", "回执", "份"),
    ("file", "files", "文件", "个"),
    ("archive", "archives", "归档", "个"),
    ("note", "notes", "笔记", "条"),
    ("template", "templates", "模板", "个"),
    ("snippet", "snippets", "片段", "段"),
    ("macro", "macros", "宏", "个"),
    ("shortcut", "shortcuts", "快捷键", "个"),
    ("theme", "themes", "主题", "款"),
    ("layout", "layouts", "布局", "套"),
    ("sidebar", "sidebars", "侧边栏", "个"),
    ("toolbar", "toolbars", "工具栏", "个"),
    ("filter", "filters", "过滤器", "个"),
    ("alert", "alerts", "警报", "条"),
    ("reminder", "reminders", "提醒", "条"),
    ("schedule", "schedules", "日程", "个"),
    ("calendar", "calendars", "日历", "个"),
    ("contact", "contacts", "联系人", "位"),
    ("thread", "threads", "会话", "个"),
    ("channel", "channels", "频道", "个"),
    ("folder", "folders", "文件夹", "个"),
    ("project", "projects", "项目", "个"),
    ("report", "reports", "报表", "份"),
    ("dataset", "datasets", "数据集", "个"),
    ("webhook", "webhooks", "回调", "个"),
    ("endpoint", "endpoints", "端点", "个"),
    ("proxy", "proxies", "代理", "个"),
    ("firewall", "firewalls", "防火墙", "项"),
    ("driver", "drivers", "驱动", "个"),
    ("plugin", "plugins", "插件", "个"),
    ("device", "devices", "设备", "台"),
    ("account", "accounts", "账户", "个"),
    ("comment", "comments", "评论", "条"),
    ("bookmark", "bookmarks", "书签", "个"),
    ("log", "logs", "日志", "条"),
    ("preset", "presets", "预设", "组"),
    ("branch", "branches", "分支", "个"),
    ("index", "indexes", "索引", "个"),
    ("key", "keys", "密钥", "把"),
    ("link", "links", "链接", "条"),
    ("tag", "tags", "标签", "个"),
    ("task", "tasks", "任务", "项"),
    ("rule", "rules", "规则", "条"),
    ("sheet", "sheets", "表格", "张"),
    ("slide", "slides", "幻灯片", "页"),
]

UI_SETTINGS: List[Tuple[str, str]] = [
    ("Dark mode", "深色模式"),
    ("Auto-save", "自动保存"),
    ("Compact view", "紧凑视图"),
    ("Spell check", "拼写检查"),
    ("Offline mode", "离线模式"),
    ("Two-factor auth", "两步验证"),
    ("Read receipts", "已读回执"),
    ("Background sync", "后台同步"),
    ("Low-power mode", "省电模式"),
    ("Data saver", "流量节省"),
    ("Auto-updates", "自动更新"),
    ("Crash reporting", "崩溃报告"),
    ("Cloud backup", "云端备份"),
    ("Proxy server", "代理服务器"),
    ("Secure DNS", "安全DNS"),
    ("High contrast", "高对比度"),
    ("Reduce motion", "减少动画"),
    ("Tab previews", "标签预览"),
    ("Split view", "分屏视图"),
    ("Focus mode", "专注模式"),
    ("Quiet hours", "免打扰"),
    ("Sound effects", "提示音效"),
    ("Auto-lock", "自动锁定"),
    ("Local cache", "本地缓存"),
    ("Encryption", "端到端加密"),
    ("Fast search", "快速搜索"),
    ("Grid layout", "网格布局"),
    ("Smart alerts", "智能通知"),
    ("Voice input", "语音输入"),
    ("Cloud sync", "云同步"),
    ("Beta channel", "测试通道"),
    ("Telemetry", "诊断数据"),
]

UI_ERRORS: List[Tuple[str, str]] = [
    ("not found", "未找到"),
    ("timed out", "已超时"),
    ("is corrupted", "已损坏"),
    ("exceeds %d MB", "超过 %d MB"),
    ("is read-only", "为只读"),
    ("permission denied", "权限不足"),
    ("already exists", "已存在"),
    ("failed to verify", "校验失败"),
    ("is unsupported", "不受支持"),
    ("connection lost", "连接断开"),
    ("quota exceeded", "配额用尽"),
    ("invalid format", "格式无效"),
    ("needs restart", "需重启"),
    ("unavailable", "不可用"),
    ("parse failed", "解析失败"),
    ("missing key", "缺少密钥"),
    ("rate limited", "已限流"),
    ("bad signature", "签名错误"),
    ("disk full", "磁盘已满"),
    ("out of memory", "内存不足"),
    ("is locked", "已锁定"),
    ("sync conflict", "同步冲突"),
    ("token expired", "令牌过期"),
    ("network error", "网络错误"),
]

UI_PERMISSIONS: List[Tuple[str, str]] = [
    ("Camera", "相机"),
    ("Microphone", "麦克风"),
    ("Location", "位置"),
    ("Contacts", "通讯录"),
    ("Notifications", "通知"),
    ("Photos", "照片"),
    ("Storage", "存储"),
    ("Bluetooth", "蓝牙"),
    ("Calendar", "日历"),
    ("Clipboard", "剪贴板"),
    ("Files", "文件"),
    ("Local network", "本地网络"),
    ("USB", "USB"),
    ("Sensors", "传感器"),
    ("Screen", "屏幕"),
    ("Downloads", "下载"),
]

UI_APPS: List[Tuple[str, str]] = [
    ("Pan Docs", "泛文档"),
    ("Pan Drive", "泛云盘"),
    ("Pan Sync", "泛同步"),
    ("Pan Studio", "泛工坊"),
    ("Pan Mail", "泛邮件"),
    ("Pan Notes", "泛笔记"),
    ("Pan Shell", "泛终端"),
    ("Pan Guard", "泛卫士"),
    ("Pan Reader", "泛阅读"),
    ("Pan Cloud", "泛云"),
    ("Pan Vault", "泛保险箱"),
]

UI_STATES: List[Tuple[str, str]] = [
    ("synced", "已同步"), ("pending", "待处理"), ("paused", "已暂停"),
    ("offline", "离线"), ("encrypted", "已加密"), ("archived", "已归档"),
    ("verified", "已验证"), ("expired", "已过期"), ("queued", "排队中"),
    ("completed", "已完成"), ("cancelled", "已取消"), ("ready", "就绪"),
    ("locked", "已锁定"), ("hidden", "已隐藏"), ("scheduled", "已计划"),
    ("updated", "已更新"), ("pinned", "已置顶"), ("muted", "已静音"),
    ("active", "已启用"), ("inactive", "未启用"), ("saved", "已保存"),
    ("uploaded", "已上传"), ("restored", "已恢复"), ("deleted", "已删除"),
]

UI_CLOUD_TARGETS: List[Tuple[str, str]] = [
    ("cloud drive", "云盘"), ("shared drive", "共享盘"), ("vault", "保险箱"),
    ("trash", "回收站"), ("team folder", "团队文件夹"), ("local disk", "本地磁盘"),
    ("backup store", "备份库"), ("cold storage", "冷存储"), ("inbox", "收件箱"),
    ("archive bin", "归档区"),
]


def _gen_ui_pair(rng: random.Random) -> Tuple[str, str, List[str], str]:
    kind = rng.choice([
        "menu", "button", "dialog", "error", "toast",
        "permission", "settings", "shortcut", "file_cloud", "status",
    ])
    v_en, v_zh = rng.choice(UI_VERBS)
    n_sg, n_pl, n_zh, clf = rng.choice(UI_NOUNS)
    sc = rng.choice(UI_SHORTCUTS)
    app_en, app_zh = rng.choice(UI_APPS)
    st_en, st_zh = rng.choice(UI_SETTINGS)
    state_en, state_zh = rng.choice(UI_STATES)

    if kind == "menu":
        m_en, m_zh = rng.choice(UI_MENUS)
        pat = rng.randrange(5)
        if pat == 0:
            en = f"{m_en} > {v_en} {n_sg} ({sc})"
            zh = f"{m_zh} > {v_zh}{n_zh} ({sc})"
        elif pat == 1:
            en = f"{m_en} > {v_en} {n_sg}..."
            zh = f"{m_zh} > {v_zh}{n_zh}..."
        elif pat == 2:
            en = f"{m_en} > {st_en}"
            zh = f"{m_zh} > {st_zh}"
        elif pat == 3:
            en = f"{m_en} > {v_en} {{count}} {n_pl}"
            zh = f"{m_zh} > {v_zh} {{count}} {clf}{n_zh}"
        else:
            en = f"{m_en} > {v_en} {{filename}}"
            zh = f"{m_zh} > {v_zh} {{filename}}"
    elif kind == "button":
        pat = rng.randrange(8)
        if pat == 0:
            en = f"{v_en} {n_sg} ({sc})"
            zh = f"{v_zh}{n_zh} ({sc})"
        elif pat == 1:
            en = f"{v_en} {{count}} {n_pl}"
            zh = f"{v_zh} {{count}} {clf}{n_zh}"
        elif pat == 2:
            en = f"{v_en} %s"
            zh = f"{v_zh} %s"
        elif pat == 3:
            en = f"{v_en} {n_sg} now"
            zh = f"立即{v_zh}{n_zh}"
        elif pat == 4:
            en = f"{v_en} {n_sg} later"
            zh = f"稍后{v_zh}{n_zh}"
        elif pat == 5:
            en = f"Confirm {n_sg} ({sc})"
            zh = f"确认{n_zh} ({sc})"
        elif pat == 6:
            en = f"Skip %d {n_pl}"
            zh = f"跳过 %d {clf}{n_zh}"
        else:
            en = f"Retry {v_en.lower()} {n_sg}"
            zh = f"重试{v_zh}{n_zh}"
    elif kind == "dialog":
        pat = rng.randrange(7)
        if pat == 0:
            en = f"{v_en} {{filename}}?"
            zh = f"确定{v_zh} {{filename}} 吗？"
        elif pat == 1:
            en = f"Save {{filename}} before {v_en.lower()}?"
            zh = f"{v_zh}前保存 {{filename}} 吗？"
        elif pat == 2:
            en = f"Discard {{count}} {n_pl}?"
            zh = f"丢弃 {{count}} {clf}{n_zh}吗？"
        elif pat == 3:
            en = f"Allow {{username}} to {v_en.lower()} {n_sg}?"
            zh = f"允许 {{username}} {v_zh}{n_zh}吗？"
        elif pat == 4:
            en = f"Remove {{count}} {n_pl}?"
            zh = f"移除 {{count}} {clf}{n_zh}吗？"
        elif pat == 5:
            en = f"Reset {st_en} for {{username}}?"
            zh = f"为 {{username}} 重置{st_zh}吗？"
        else:
            en = f"Sign out {{username}} on %d {n_pl}?"
            zh = f"在 %d {clf}{n_zh}上退出 {{username}}？"
    elif kind == "error":
        err_en, err_zh = rng.choice(UI_ERRORS)
        pat = rng.randrange(6)
        if pat == 0:
            en = f"Error: {{filename}} {err_en}."
            zh = f"错误：{{filename}} {err_zh}。"
        elif pat == 1:
            en = f"Cannot {v_en.lower()} %s: {err_en}."
            zh = f"无法{v_zh} %s：{err_zh}。"
        elif pat == 2:
            en = f"{n_sg.capitalize()} failed: {err_en}."
            zh = f"{n_zh}失败：{err_zh}。"
        elif pat == 3:
            en = f"{{username}} {n_sg}: {err_en}."
            zh = f"{{username}} 的{n_zh}{err_zh}。"
        elif pat == 4:
            en = f"Saved %d {n_pl} failed: {err_en}."
            zh = f"保存 %d {clf}{n_zh}失败：{err_zh}。"
        else:
            en = f"Code %d: {n_sg} {err_en}."
            zh = f"错误码 %d：{n_zh}{err_zh}。"
    elif kind == "toast":
        pat = rng.randrange(6)
        if pat == 0:
            en = f"{{username}} shared {{filename}}."
            zh = f"{{username}} 分享了 {{filename}}。"
        elif pat == 1:
            en = f"{{count}} {n_pl} {state_en}."
            zh = f"{{count}} {clf}{n_zh}{state_zh}。"
        elif pat == 2:
            en = f"%d new {n_pl} for {{username}}."
            zh = f"{{username}} 有 %d {clf}新{n_zh}。"
        elif pat == 3:
            en = f"{{filename}} {state_en} at %s."
            zh = f"{{filename}} 于 %s {state_zh}。"
        elif pat == 4:
            en = f"Done: {v_en.lower()} {{count}} {n_pl}."
            zh = f"完成：已{v_zh} {{count}} {clf}{n_zh}。"
        else:
            en = f"{app_en}: %d {n_pl} {state_en}."
            zh = f"{app_zh}：%d {clf}{n_zh}{state_zh}。"
    elif kind == "permission":
        p_en, p_zh = rng.choice(UI_PERMISSIONS)
        pat = rng.randrange(5)
        if pat == 0:
            en = f"Allow {app_en}: {p_en}?"
            zh = f"允许{app_zh}访问{p_zh}？"
        elif pat == 1:
            en = f"{p_en} needed for {n_sg}."
            zh = f"{n_zh}需要{p_zh}权限。"
        elif pat == 2:
            en = f"Grant {p_en} to {{username}}?"
            zh = f"向 {{username}} 授予{p_zh}权限？"
        elif pat == 3:
            en = f"{p_en} denied for {app_en}."
            zh = f"{app_zh}的{p_zh}权限被拒。"
        else:
            en = f"Allow {p_en} on {n_sg} (%s)?"
            zh = f"在{n_zh}(%s)上允许{p_zh}？"
    elif kind == "settings":
        pat = rng.randrange(5)
        if pat == 0:
            en = f"{st_en}: %s"
            zh = f"{st_zh}：%s"
        elif pat == 1:
            en = f"Enable {st_en} for {n_pl}"
            zh = f"为{n_zh}启用{st_zh}"
        elif pat == 2:
            en = f"Clear {n_sg} after %d days"
            zh = f"%d 天后清理{n_zh}"
        elif pat == 3:
            en = f"Keep {{count}} {n_pl}"
            zh = f"保留 {{count}} {clf}{n_zh}"
        else:
            en = f"Sync {n_pl} via {st_en}"
            zh = f"通过{st_zh}同步{n_zh}"
    elif kind == "shortcut":
        pat = rng.randrange(4)
        if pat == 0:
            en = f"Press {sc} to {v_en.lower()} {n_sg}"
            zh = f"按 {sc} {v_zh}{n_zh}"
        elif pat == 1:
            en = f"{sc}: {v_en} {n_sg}"
            zh = f"{sc}：{v_zh}{n_zh}"
        elif pat == 2:
            en = f"{v_en} {{filename}} ({sc})"
            zh = f"{v_zh} {{filename}} ({sc})"
        else:
            en = f"Hold {sc} for {n_sg}"
            zh = f"长按 {sc} 查看{n_zh}"
    elif kind == "file_cloud":
        ct_en, ct_zh = rng.choice(UI_CLOUD_TARGETS)
        pat = rng.randrange(5)
        if pat == 0:
            en = f"{v_en} {{filename}} to {ct_en}"
            zh = f"将 {{filename}} {v_zh}至{ct_zh}"
        elif pat == 1:
            en = f"{v_en} {{count}} {n_pl} from {ct_en}"
            zh = f"从{ct_zh}{v_zh} {{count}} {clf}{n_zh}"
        elif pat == 2:
            en = f"Sync {{filename}} with {ct_en}"
            zh = f"将 {{filename}} 同步到{ct_zh}"
        elif pat == 3:
            en = f"Share {n_sg} %s to {ct_en}"
            zh = f"将{n_zh} %s 分享至{ct_zh}"
        else:
            en = f"{ct_en.capitalize()}: {{count}} {n_pl} {state_en}"
            zh = f"{ct_zh}：{{count}} {clf}{n_zh}{state_zh}"
    else:  # status
        pat = rng.randrange(4)
        if pat == 0:
            en = f"{n_sg.capitalize()}: {state_en} (%d%%)"
            zh = f"{n_zh}：{state_zh} (%d%%)"
        elif pat == 1:
            en = f"{{count}} / %d {n_pl} {state_en}"
            zh = f"{{count}} / %d {clf}{n_zh}{state_zh}"
        elif pat == 2:
            en = f"Last {n_sg} sync: %s"
            zh = f"上次{n_zh}同步：%s"
        else:
            en = f"{{username}} {n_sg}: {state_en}"
            zh = f"{{username}} 的{n_zh}{state_zh}"

    must = _dedup_preserve(_UI_PLACEHOLDER_RE.findall(en))
    # Keep only placeholders that appear verbatim in tgt (which is all of them by construction)
    must = [m for m in must if m in zh]
    return en, zh, must, kind


# ---------------------------------------------------------------------------
# Domain 2: Entities / Numbers / Formatting (b580_bucket=32|64)
# ---------------------------------------------------------------------------

_SI_UNITS = ["ms", "MiB", "GB/s", "km", "kg"]
_URL_HOSTS = [
    "https://api.northstar.example",
    "https://docs.pan-nmt.example",
    "https://billing.harbor.example",
    "https://status.cobalt.example",
    "https://track.meridian.example",
    "https://portal.veridian.example",
    "https://sla.redwood.example",
    "https://ops.solstice.example",
]
_URL_PATHS = [
    "/v2/invoices", "/releases/notes", "/shipments/track", "/metrics/export",
    "/orders/detail", "/billing/summary", "/benchmarks/latency", "/api/status",
    "/sla/reports", "/audits/log",
]
_COMPANIES: List[Tuple[str, str]] = [
    ("Northstar Logistics", "北星物流"),
    ("Harbor Freight Analytics", "港湾货运科技"),
    ("Cobalt Systems", "钴石系统"),
    ("Meridian Biotech", "子午线生物"),
    ("Veridian Energy", "翠谷能源"),
    ("Redwood Semiconductors", "红杉半导体"),
    ("Cedar Cloud Corp", "雪松云计算"),
    ("Solstice Robotics", "至日机器人"),
    ("Atlas Payments", "寰宇支付"),
    ("Boreal Telecom", "极光通信"),
    ("Summit Materials", "巅峰材料"),
    ("Aurora MedTech", "极光医疗"),
]
_CITIES: List[Tuple[str, str]] = [
    ("Tokyo", "东京"), ("Seattle", "西雅图"), ("Frankfurt", "法兰克福"),
    ("London", "伦敦"), ("Singapore", "新加坡"), ("Austin", "奥斯汀"),
    ("Zurich", "苏黎世"), ("Osaka", "大阪"), ("Munich", "慕尼黑"),
    ("Toronto", "多伦多"), ("Seoul", "首尔"), ("Dublin", "都柏林"),
]
_SKU_PREFIXES = ["AX", "BN", "CK", "DV", "EL", "FT", "GH", "KM", "NP", "QR", "ST", "WX"]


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
    ver = f"v{rng.randint(1, 6)}.{rng.randint(0, 29)}.{rng.randint(0, 19)}"
    sku = f"SKU-{rng.choice(_SKU_PREFIXES)}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
    url = f"{rng.choice(_URL_HOSTS)}{rng.choice(_URL_PATHS)}/{rng.randint(1000, 99999)}"
    return {
        "amount": amount,
        "pct": pct,
        "iso_date": iso_date,
        "si_val": si_val,
        "ver": ver,
        "sku": sku,
        "url": url,
    }


def _gen_entities_pair(rng: random.Random) -> Tuple[str, str, List[str], str]:
    sub = rng.choice(["finance", "logistics", "sla", "engineering"])
    e = _sample_entities(rng)
    co_en, co_zh = rng.choice(_COMPANIES)
    city_en, city_zh = rng.choice(_CITIES)
    q = rng.randint(1, 4)

    if sub == "finance":
        pat = rng.randrange(5)
        if pat == 0:
            en = f"{co_en} settled {e['amount']} on {e['iso_date']} (up {e['pct']} YoY); see {e['url']}."
            zh = f"{co_zh}于 {e['iso_date']} 结算 {e['amount']}（同比上涨 {e['pct']}），详情见 {e['url']}。"
        elif pat == 1:
            en = f"Invoice for {e['sku']} totals {e['amount']}, due {e['iso_date']}, tax rate {e['pct']}."
            zh = f"货号 {e['sku']} 发票总额 {e['amount']}，到期日 {e['iso_date']}，税率 {e['pct']}。"
        elif pat == 2:
            en = f"Quarterly fee adjusted by {e['pct']} to {e['amount']} effective {e['iso_date']} ({e['ver']})."
            zh = f"季度费用自 {e['iso_date']} 起调整 {e['pct']} 至 {e['amount']}（{e['ver']}）。"
        elif pat == 3:
            en = f"Audit on {e['iso_date']} recorded {e['amount']} variance ({e['pct']}) at {e['url']}."
            zh = f"{e['iso_date']} 审计记录差异 {e['amount']}（占比 {e['pct']}），见 {e['url']}。"
        else:
            en = f"Q{q} order {e['sku']} closed in {city_en} for {e['amount']} ({e['pct']} margin) on {e['iso_date']}."
            zh = f"{city_zh}第{q}季度订单 {e['sku']} 于 {e['iso_date']} 成交，金额 {e['amount']}（毛利 {e['pct']}）。"
    elif sub == "logistics":
        pat = rng.randrange(5)
        if pat == 0:
            en = f"Shipment {e['sku']} ({e['si_val']}) departed {city_en} on {e['iso_date']}; track at {e['url']}."
            zh = f"运单 {e['sku']}（{e['si_val']}）于 {e['iso_date']} 从{city_zh}发出，追踪：{e['url']}。"
        elif pat == 1:
            en = f"Carrier billed {e['amount']} for {e['si_val']} express haul arriving {e['iso_date']}."
            zh = f"承运商就 {e['si_val']} 加急运输收费 {e['amount']}，预计 {e['iso_date']} 送达。"
        elif pat == 2:
            en = f"Route update cut {e['sku']} transit by {e['pct']} across {e['si_val']} since {e['iso_date']}."
            zh = f"自 {e['iso_date']} 起，{e['sku']} 在 {e['si_val']} 航线耗时下降 {e['pct']}。"
        elif pat == 3:
            en = f"Manifest {e['sku']} lists {e['si_val']}, insured value {e['amount']}, ETA {e['iso_date']}."
            zh = f"清单 {e['sku']} 标注 {e['si_val']}，保价 {e['amount']}，预计到达 {e['iso_date']}。"
        else:
            en = f"{co_en} shipped {e['sku']} ({e['si_val']}) to {city_en} on {e['iso_date']} for {e['amount']}."
            zh = f"{co_zh}于 {e['iso_date']} 将 {e['sku']}（{e['si_val']}）发往{city_zh}，运费 {e['amount']}。"
    elif sub == "sla":
        pat = rng.randrange(4)
        if pat == 0:
            en = f"SLA for {co_en} ({e['ver']}) guarantees {e['pct']} uptime and {e['si_val']} response; {e['url']}."
            zh = f"{co_zh} SLA（{e['ver']}）承诺可用性 {e['pct']} 及 {e['si_val']} 响应，见 {e['url']}。"
        elif pat == 1:
            en = f"{co_en} renewed {e['sku']} at {e['amount']} ({e['pct']} discount) effective {e['iso_date']}."
            zh = f"{co_zh}自 {e['iso_date']} 起续签 {e['sku']}，总额 {e['amount']}（折扣 {e['pct']}）。"
        elif pat == 2:
            en = f"Pricing {e['ver']} sets {e['sku']} at {e['amount']} with {e['pct']} SLA credit cap on {e['iso_date']}."
            zh = f"定价 {e['ver']} 自 {e['iso_date']} 起将 {e['sku']} 定为 {e['amount']}，SLA 赔付上限 {e['pct']}。"
        else:
            en = f"Regional SLA in {city_en} ({e['ver']}) requires {e['si_val']} failover and {e['pct']} reliability."
            zh = f"{city_zh}区域 SLA（{e['ver']}）要求 {e['si_val']} 故障切换及 {e['pct']} 可靠性。"
    else:  # engineering
        pat = rng.randrange(5)
        if pat == 0:
            en = f"Release {e['ver']} cut p95 latency to {e['si_val']} ({e['pct']} faster) on {e['iso_date']}; {e['url']}."
            zh = f"版本 {e['ver']} 于 {e['iso_date']} 将 P95 延迟降至 {e['si_val']}（提速 {e['pct']}），见 {e['url']}。"
        elif pat == 1:
            en = f"Node upgrade {e['ver']} handles {e['si_val']} while lowering cost {e['pct']} ({e['amount']}/mo)."
            zh = f"节点升级至 {e['ver']} 后达 {e['si_val']}，成本下降 {e['pct']}（{e['amount']}/月）。"
        elif pat == 2:
            en = f"Benchmark on {e['iso_date']} logged {e['si_val']} for {e['sku']} running {e['ver']}."
            zh = f"{e['iso_date']} 基准测试记录 {e['sku']} 在 {e['ver']} 下达到 {e['si_val']}。"
        elif pat == 3:
            en = f"Patch {e['ver']} fixed a {e['pct']} memory spike ({e['si_val']}); details at {e['url']}."
            zh = f"补丁 {e['ver']} 修复了 {e['pct']} 内存波动（{e['si_val']}），详情：{e['url']}。"
        else:
            en = f"Cluster {e['sku']} in {city_en} hit {e['si_val']} throughput on {e['iso_date']} ({e['ver']})."
            zh = f"{city_zh}集群 {e['sku']} 于 {e['iso_date']} 达到 {e['si_val']} 吞吐（{e['ver']}）。"

    must = _dedup_preserve([e[k] for k in ("amount", "pct", "iso_date", "si_val", "ver", "sku", "url") if e[k] in en and e[k] in zh])
    return en, zh, must, sub


# ---------------------------------------------------------------------------
# Domain 3: Modern Conversational / Spoken Dialogue (b580_bucket=32)
# ---------------------------------------------------------------------------

_DLG_OPENERS: List[Tuple[str, str]] = [
    ("Hey,", "嘿，"),
    ("Quick question,", "问一下，"),
    ("By the way,", "对了，"),
    ("Just checking,", "确认一下，"),
    ("Heads up,", "提醒一下，"),
    ("Before I forget,", "差点忘了，"),
    ("Sorry to bother you,", "不好意思打扰下，"),
    ("Honestly,", "说真的，"),
    ("Wait,", "等等，"),
    ("Good news,", "好消息，"),
    ("Actually,", "其实，"),
    ("One quick thing,", "说个小事，"),
    ("FYI,", "同步一下，"),
    ("Listen,", "听着，"),
]

_DLG_CLOSERS: List[Tuple[str, str]] = [
    ("thanks!", "谢谢！"),
    ("sound good?", "行不行？"),
    ("let me know.", "告诉我一声。"),
    ("if that works.", "如果方便的话。"),
    ("no rush.", "不着急。"),
    ("appreciate it.", "多谢啦。"),
    ("what do you think?", "你觉得呢？"),
    ("just to be safe.", "稳妥起见。"),
    ("before noon.", "中午前。"),
    ("when you can.", "有空时。"),
    ("please.", "拜托了。"),
    ("really helpful.", "太有帮助了。"),
]

_TIME_SLOTS: List[Tuple[str, str]] = [
    ("five minutes", "五分钟"), ("ten minutes", "十分钟"), ("fifteen minutes", "十五分钟"),
    ("twenty minutes", "二十分钟"), ("half an hour", "半小时"), ("one hour", "一小时"),
]
_DAY_SLOTS: List[Tuple[str, str]] = [
    ("Monday", "周一"), ("Tuesday", "周二"), ("Wednesday", "周三"),
    ("Thursday", "周四"), ("Friday", "周五"), ("tomorrow", "明天"),
    ("this afternoon", "今天下午"), ("next week", "下周"), ("this evening", "今晚"),
]
_WORK_DOCS: List[Tuple[str, str]] = [
    ("design doc", "设计文档"), ("release plan", "发布计划"), ("slide deck", "汇报材料"),
    ("budget sheet", "预算表"), ("roadmap", "路线图"), ("test report", "测试报告"),
    ("sprint notes", "迭代纪要"), ("spec", "规格说明"), ("checklist", "检查清单"),
]
_TECH_FEATURES: List[Tuple[str, str]] = [
    ("dark mode", "深色模式"), ("screen share", "共享屏幕"), ("two-factor login", "两步登录"),
    ("desktop sync", "桌面同步"), ("voice chat", "语音通话"), ("notifications", "消息通知"),
    ("keyboard shortcuts", "快捷键"), ("auto-save", "自动保存"), ("file preview", "文件预览"),
]
_TECH_OS: List[Tuple[str, str]] = [
    ("Chrome", "Chrome"), ("Safari", "Safari"), ("macOS", "macOS"),
    ("Windows", "Windows"), ("iOS", "iOS"), ("Android", "Android"),
]
_TRAVEL_PLACES: List[Tuple[str, str]] = [
    ("airport", "机场"), ("train station", "火车站"), ("hotel", "酒店"),
    ("subway stop", "地铁站"), ("terminal", "航站楼"), ("gate", "登机口"),
    ("downtown", "市中心"), ("museum", "博物馆"), ("ferry dock", "码头"),
]
_DAILY_FOOD: List[Tuple[str, str]] = [
    ("oat milk", "燕麦奶"), ("coffee beans", "咖啡豆"), ("sourdough bread", "酸面包"),
    ("green tea", "绿茶"), ("fresh fruit", "新鲜水果"), ("pasta", "意面"),
    ("ramen", "拉面"), ("salad", "沙拉"), ("eggs", "鸡蛋"),
]
_SHOP_ITEMS: List[Tuple[str, str]] = [
    ("jacket", "外套"), ("shoes", "鞋子"), ("backpack", "背包"),
    ("keyboard", "键盘"), ("mug", "马克杯"), ("lamp", "台灯"),
    ("notebook", "笔记本"), ("sweater", "毛衣"), ("headphones", "耳机"),
]
_SHOP_SIZES: List[Tuple[str, str]] = [
    ("small", "小码"), ("medium", "中码"), ("large", "大码"),
    ("black", "黑色"), ("navy", "藏青色"), ("silver", "银色"),
    ("matte", "哑光款"), ("glossy", "亮面款"),
]
_MEETING_TYPES: List[Tuple[str, str]] = [
    ("standup", "站会"), ("sync", "同步会"), ("demo", "演示会"),
    ("review", "评审会"), ("coffee chat", "咖啡聊天"), ("call", "电话会议"),
    ("kickoff", "启动会"), ("retro", "复盘会"),
]
_NUM_SMALL: List[Tuple[str, str]] = [
    ("two", "两"), ("three", "三"), ("four", "四"), ("five", "五"),
]


def _gen_dialogue_pair(rng: random.Random) -> Tuple[str, str, str]:
    scenario = rng.choice(["workplace", "tech_support", "travel", "daily_life", "shopping", "scheduling"])
    op_en, op_zh = rng.choice(_DLG_OPENERS)
    cl_en, cl_zh = rng.choice(_DLG_CLOSERS)
    ts_en, ts_zh = rng.choice(_TIME_SLOTS)
    day_en, day_zh = rng.choice(_DAY_SLOTS)
    n_en, n_zh = rng.choice(_NUM_SMALL)

    if scenario == "workplace":
        doc_en, doc_zh = rng.choice(_WORK_DOCS)
        mtg_en, mtg_zh = rng.choice(_MEETING_TYPES)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"can we move the {mtg_en} back {ts_en}", f"能不能把{mtg_zh}往后挪{ts_zh}"
        elif pat == 1:
            c_en, c_zh = f"I left {n_en} comments on the {doc_en}", f"我在{doc_zh}里留了{n_zh}条评论"
        elif pat == 2:
            c_en, c_zh = f"mind sharing the {doc_en} link for {day_en}", f"麻烦发一下{day_zh}的{doc_zh}链接"
        elif pat == 3:
            c_en, c_zh = f"I can handle the {doc_en} after the {mtg_en}", f"{mtg_zh}后我来处理{doc_zh}"
        elif pat == 4:
            c_en, c_zh = f"we should review the {doc_en} before {day_en}", f"我们最好在{day_zh}前审完{doc_zh}"
        elif pat == 5:
            c_en, c_zh = f"the client wants a {ts_en} {mtg_en} {day_en}", f"客户想{day_zh}开个{ts_zh}的{mtg_zh}"
        elif pat == 6:
            c_en, c_zh = f"did you update the {doc_en} yet", f"你更新完{doc_zh}了吗"
        else:
            c_en, c_zh = f"let's trim the {doc_en} before the {mtg_en}", f"咱们在{mtg_zh}前精简下{doc_zh}"
    elif scenario == "tech_support":
        feat_en, feat_zh = rng.choice(_TECH_FEATURES)
        os_en, os_zh = rng.choice(_TECH_OS)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"{feat_en} stopped working on {os_en}", f"{os_zh}上的{feat_zh}突然不能用了"
        elif pat == 1:
            c_en, c_zh = f"my {feat_en} freezes after {ts_en}", f"我的{feat_zh}过了{ts_zh}就会卡住"
        elif pat == 2:
            c_en, c_zh = f"I restarted {n_en} times on {os_en}", f"我在{os_zh}上重启了{n_zh}次"
        elif pat == 3:
            c_en, c_zh = f"the {feat_en} error started {day_en}", f"{feat_zh}报错是从{day_zh}开始的"
        elif pat == 4:
            c_en, c_zh = f"can you check {feat_en} on {os_en}", f"能帮我查下{os_zh}的{feat_zh}吗"
        elif pat == 5:
            c_en, c_zh = f"is there a fix for {feat_en} on {os_en}", f"{os_zh}的{feat_zh}有解决办法吗"
        elif pat == 6:
            c_en, c_zh = f"{feat_en} logs me out every {ts_en}", f"{feat_zh}每{ts_zh}就会退出登录"
        else:
            c_en, c_zh = f"I updated {os_en} and lost {feat_en}", f"更新{os_zh}后{feat_zh}没反应了"
    elif scenario == "travel":
        pl_en, pl_zh = rng.choice(_TRAVEL_PLACES)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"how far is the {pl_en} on foot", f"走到{pl_zh}大概需要多久"
        elif pat == 1:
            c_en, c_zh = f"we leave for the {pl_en} in {ts_en}", f"我们{ts_zh}后出发去{pl_zh}"
        elif pat == 2:
            c_en, c_zh = f"can you hold {n_en} bags at the {pl_en}", f"能在{pl_zh}先寄存{n_zh}个包吗"
        elif pat == 3:
            c_en, c_zh = f"is the bus to the {pl_en} running {day_en}", f"去{pl_zh}的巴士{day_zh}正常发车吗"
        elif pat == 4:
            c_en, c_zh = f"let's take a taxi to the {pl_en}", f"咱们打车去{pl_zh}吧"
        elif pat == 5:
            c_en, c_zh = f"I got to the {pl_en} {ts_en} early", f"我提前{ts_zh}到了{pl_zh}"
        elif pat == 6:
            c_en, c_zh = f"which exit leads to the {pl_en}", f"哪个出口能直接到{pl_zh}"
        else:
            c_en, c_zh = f"traffic near the {pl_en} looks light {day_en}", f"{day_zh}{pl_zh}附近交通挺顺畅的"
    elif scenario == "daily_life":
        fd_en, fd_zh = rng.choice(_DAILY_FOOD)
        pl_en, pl_zh = rng.choice(_TRAVEL_PLACES)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"I forgot to buy {fd_en} {day_en}", f"我{day_zh}忘记买{fd_zh}了"
        elif pat == 1:
            c_en, c_zh = f"that spot by the {pl_en} has great {fd_en}", f"{pl_zh}旁边那家店的{fd_zh}超好吃"
        elif pat == 2:
            c_en, c_zh = f"let's grab {fd_en} in {ts_en}", f"咱们{ts_zh}后去吃点{fd_zh}吧"
        elif pat == 3:
            c_en, c_zh = f"I picked up {n_en} packs of {fd_en}", f"我顺手买了{n_zh}份{fd_zh}"
        elif pat == 4:
            c_en, c_zh = f"weather is nice for a walk to the {pl_en}", f"今天天气很适合散步去{pl_zh}"
        elif pat == 5:
            c_en, c_zh = f"should we cook {fd_en} {day_en}", f"我们{day_zh}要不要做点{fd_zh}"
        elif pat == 6:
            c_en, c_zh = f"I walked {ts_en} past the {pl_en}", f"我沿着{pl_zh}多走了{ts_zh}"
        else:
            c_en, c_zh = f"we are almost out of {fd_en}", f"家里{fd_zh}快吃完了"
    elif scenario == "shopping":
        it_en, it_zh = rng.choice(_SHOP_ITEMS)
        sz_en, sz_zh = rng.choice(_SHOP_SIZES)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"do you have this {it_en} in {sz_en}", f"这个{it_zh}还有{sz_zh}吗"
        elif pat == 1:
            c_en, c_zh = f"can I exchange {n_en} {it_en}s for {sz_en}", f"能把这{n_zh}个{it_zh}换成{sz_zh}吗"
        elif pat == 2:
            c_en, c_zh = f"will the {sz_en} {it_en} arrive by {day_en}", f"{sz_zh}{it_zh}{day_zh}前能送到吗"
        elif pat == 3:
            c_en, c_zh = f"I am comparing the {it_en} in {sz_en}", f"我正在挑{sz_zh}的{it_zh}"
        elif pat == 4:
            c_en, c_zh = f"is the {it_en} on sale {day_en}", f"这个{it_zh}{day_zh}有打折吗"
        elif pat == 5:
            c_en, c_zh = f"can I reserve this {sz_en} {it_en} for {ts_en}", f"能帮我留{ts_zh}这个{sz_zh}{it_zh}吗"
        elif pat == 6:
            c_en, c_zh = f"the {it_en} code failed at checkout", f"这个{it_zh}的优惠码结账没生效"
        else:
            c_en, c_zh = f"do you sell warranty for this {it_en}", f"这个{it_zh}有额外延保吗"
    else:  # scheduling
        mtg_en, mtg_zh = rng.choice(_MEETING_TYPES)
        pat = rng.randrange(8)
        if pat == 0:
            c_en, c_zh = f"I am free {day_en} for a {ts_en} {mtg_en}", f"我{day_zh}有空开{ts_zh}的{mtg_zh}"
        elif pat == 1:
            c_en, c_zh = f"I'll be {ts_en} late to the {mtg_en}", f"{mtg_zh}我可能晚到{ts_zh}"
        elif pat == 2:
            c_en, c_zh = f"can we reschedule the {mtg_en} to {day_en}", f"能把{mtg_zh}改到{day_zh}吗"
        elif pat == 3:
            c_en, c_zh = f"we only need {ts_en} for the {mtg_en}", f"这个{mtg_zh}只需要{ts_zh}"
        elif pat == 4:
            c_en, c_zh = f"I have {n_en} other {mtg_en}s {day_en}", f"我{day_zh}还有{n_zh}场{mtg_zh}"
        elif pat == 5:
            c_en, c_zh = f"let's skip the {mtg_en} on {day_en}", f"{day_zh}的{mtg_zh}咱们先跳过吧"
        elif pat == 6:
            c_en, c_zh = f"does {day_en} work for our {mtg_en}", f"{day_zh}开咱们的{mtg_zh}合适吗"
        else:
            c_en, c_zh = f"send the {mtg_en} invite for {day_en}", f"请发一下{day_zh}的{mtg_zh}邀请"

    sep_en = rng.choice([", ", " — "])
    en = re.sub(r"\s+", " ", f"{op_en} {c_en}{sep_en}{cl_en}").strip()
    if en[-1] not in ".!?":
        en += "."
    zh = f"{op_zh}{c_zh}，{cl_zh}"
    return en, zh, scenario


# ---------------------------------------------------------------------------
# Domain 4: Technical / API / Cloud / ML-Infra Docs (b580_bucket=64)
# ---------------------------------------------------------------------------

_TECH_FLAGS = [
    "--workers", "--batch-size", "--timeout", "--max-retries", "--output-dir",
    "--dry-run", "--config", "--format", "--profile", "--checkpoint",
    "--concurrency", "--prefetch", "--log-level", "--cache-dir", "--bucket-size",
    "--quantization", "--endpoint", "--region",
]

_TECH_COMPONENTS: List[Tuple[str, str]] = [
    ("gRPC gateway", "gRPC 网关"),
    ("inference worker", "推理工作进程"),
    ("token bucket limiter", "令牌桶限流器"),
    ("object store client", "对象存储客户端"),
    ("schema validator", "模式校验器"),
    ("scheduler daemon", "调度守护进程"),
    ("WAL compactor", "预写日志压缩器"),
    ("metrics exporter", "指标导出器"),
    ("model router", "模型路由器"),
    ("KV cache manager", "KV 缓存管理器"),
    ("batch dispatcher", "批处理分发器"),
    ("ingress proxy", "入口代理"),
    ("embedding server", "向量服务"),
    ("feature store", "特征存储"),
    ("audit pipeline", "审计流水线"),
    ("artifact registry", "制品仓库"),
    ("stream processor", "流式处理器"),
    ("secret manager", "密钥管理器"),
    ("load balancer", "负载均衡器"),
    ("query planner", "查询规划器"),
    ("shard coordinator", "分片协调器"),
    ("checkpoint writer", "检查点写入器"),
]

_TECH_CODES = [
    "400 Bad Request", "401 Unauthorized", "403 Forbidden", "404 Not Found",
    "408 Request Timeout", "409 Conflict", "429 Too Many Requests",
    "500 Internal Server Error", "502 Bad Gateway", "503 Service Unavailable",
    "504 Gateway Timeout", "RESOURCE_EXHAUSTED",
]

_TECH_METRICS: List[Tuple[str, str]] = [
    ("p95 latency", "P95 延迟"),
    ("p99 latency", "P99 延迟"),
    ("queue depth", "队列深度"),
    ("token throughput", "token 吞吐量"),
    ("cache hit ratio", "缓存命中率"),
    ("error rate", "错误率"),
    ("memory usage", "内存占用"),
    ("GPU utilization", "GPU 利用率"),
]

_TECH_FORMATS = ["JSONL", "Parquet", "Arrow", "Protobuf", "Safetensors", "ONNX", "MSGPack"]
_TECH_ENVS: List[Tuple[str, str]] = [
    ("staging", "预发环境"), ("production", "生产环境"),
    ("edge CPU", "边缘 CPU"), ("GPU cluster", "GPU 集群"),
    ("canary pool", "灰度节点池"), ("multi-region", "多区域"),
]


def _gen_tech_pair(rng: random.Random) -> Tuple[str, str, List[str], str]:
    sub = rng.choice(["cli", "api_error", "deployment", "ml_infra", "observability", "storage", "networking", "security"])
    comp_en, comp_zh = rng.choice(_TECH_COMPONENTS)
    flag = rng.choice(_TECH_FLAGS)
    code = rng.choice(_TECH_CODES)
    met_en, met_zh = rng.choice(_TECH_METRICS)
    fmt = rng.choice(_TECH_FORMATS)
    env_en, env_zh = rng.choice(_TECH_ENVS)
    ver = f"v{rng.randint(1, 5)}.{rng.randint(0, 19)}.{rng.randint(0, 12)}"
    ms = rng.choice([15, 25, 50, 75, 100, 150, 250, 500, 750, 1000, 1500, 2000])
    num = rng.choice([2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512])
    must: List[str] = []

    if sub == "cli":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Pass `{flag}={num}` to the {comp_en} CLI ({ver}) in {env_en} to cap concurrency and avoid OOM."
            zh = f"在{env_zh}向{comp_zh}命令行传入 `{flag}={num}`（{ver}），以限制并发度并避免内存溢出。"
            must = [flag, str(num), ver]
        else:
            en = f"Run {comp_en} ({ver}) with `{flag}` and output format `{fmt}` to export {met_en} every {ms}ms."
            zh = f"使用 `{flag}` 和 `{fmt}` 格式运行{comp_zh}（{ver}），每 {ms}ms 导出一次{met_zh}。"
            must = [flag, fmt, ver, str(ms)]
    elif sub == "api_error":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"When the {comp_en} returns `{code}`, retry with exponential backoff starting at {ms}ms and log the trace ID."
            zh = f"当{comp_zh}返回 `{code}` 时，从 {ms}ms 起执行指数退避重试并记录追踪 ID。"
            must = [code, str(ms)]
        else:
            en = f"In {env_en}, map `{code}` from {comp_en} ({ver}) to a retryable error after {num} attempts."
            zh = f"在{env_zh}中，将{comp_zh}（{ver}）的 `{code}` 在 {num} 次尝试后映射为可重试错误。"
            must = [code, ver, str(num)]
    elif sub == "deployment":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Deploy {comp_en} {ver} to {env_en} with health probes and drain connections for {ms}ms before shutdown."
            zh = f"将{comp_zh} {ver} 部署到{env_zh}时配置健康探针，并在关闭前预留 {ms}ms 排空连接。"
            must = [ver, str(ms)]
        else:
            en = f"Scale {comp_en} to {num} replicas in {env_en} when {met_en} exceeds the {ms}ms threshold."
            zh = f"当{met_zh}超过 {ms}ms 阈值时，在{env_zh}将{comp_zh}扩缩至 {num} 个副本。"
            must = [str(num), str(ms)]
    elif sub == "ml_infra":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Bucket sequences to {num} tokens in the {comp_en} ({ver}) on {env_en} to reduce padding overhead."
            zh = f"在{env_zh}的{comp_zh}（{ver}）中将序列按 {num} 个 token 分桶，以降低填充开销。"
            must = [str(num), ver]
        else:
            en = f"Load quantized {fmt} weights into {comp_en} ({ver}) with `{flag}={num}` for stable {met_en}."
            zh = f"使用 `{flag}={num}` 将量化 {fmt} 权重加载至{comp_zh}（{ver}），以稳定{met_zh}。"
            must = [fmt, ver, flag, str(num)]
    elif sub == "observability":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Export {met_en} histograms from {comp_en} ({ver}) every {ms}ms so alerts fire before saturation."
            zh = f"每 {ms}ms 从{comp_zh}（{ver}）导出{met_zh}直方图，确保在饱和前触发告警。"
            must = [ver, str(ms)]
        else:
            en = f"Tag {met_en} traces in {env_en} with `{flag}` and sample {num}% of `{code}` failures."
            zh = f"在{env_zh}为{met_zh}链路添加 `{flag}` 标签，并采样 {num}% 的 `{code}` 失败请求。"
            must = [flag, str(num), code]
    elif sub == "storage":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Enable checksum checks on {comp_en} (`{flag}`) so partial {fmt} shards from {ver} are quarantined."
            zh = f"在{comp_zh}启用校验和检查（`{flag}`），以便隔离来自 {ver} 的残缺 {fmt} 分片。"
            must = [flag, fmt, ver]
        else:
            en = f"Compact {fmt} segments in {comp_en} every {ms}ms in {env_en} while keeping {num} snapshots."
            zh = f"在{env_zh}每 {ms}ms 压缩一次{comp_zh}中的 {fmt} 分段，并保留 {num} 个快照。"
            must = [fmt, str(ms), str(num)]
    elif sub == "networking":
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Set HTTP/2 keepalive on {comp_en} to {ms}ms and trip the circuit breaker after {num} `{code}` responses."
            zh = f"将{comp_zh}的 HTTP/2 保活设为 {ms}ms，并在连续 {num} 次 `{code}` 响应后触发熔断。"
            must = [str(ms), str(num), code]
        else:
            en = f"Route {fmt} payloads across {env_en} via {comp_en} ({ver}) with a {ms}ms read timeout."
            zh = f"在{env_zh}通过{comp_zh}（{ver}）路由 {fmt} 载荷，并设置 {ms}ms 读取超时。"
            must = [fmt, ver, str(ms)]
    else:  # security
        pat = rng.randrange(2)
        if pat == 0:
            en = f"Rotate mTLS certificates for {comp_en} every {num} days in {env_en} and reject `{code}` callers."
            zh = f"在{env_zh}每 {num} 天轮换{comp_zh}的 mTLS 证书，并拒绝 `{code}` 调用方。"
            must = [str(num), code]
        else:
            en = f"Validate signed tokens in {comp_en} ({ver}) with `{flag}` within {ms}ms to block unauthorized access."
            zh = f"在{comp_zh}（{ver}）中启用 `{flag}` 于 {ms}ms 内校验签名令牌，以拦截未授权访问。"
            must = [ver, flag, str(ms)]

    return en, zh, _dedup_preserve(must), sub


# ---------------------------------------------------------------------------
# Multi-process worker function
# ---------------------------------------------------------------------------

def _generate_chunk_worker(
    domain: str,
    count: int,
    worker_seed: int,
    chunk_id: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Return (passing_rows, total_checked, total_dropped)."""
    rng = random.Random(worker_seed)
    hfilter = HeuristicFilter(FilterConfig(check_must_preserve=True))
    rows: List[Dict[str, Any]] = []
    seen_local: Set[str] = set()
    checked = 0
    dropped = 0

    max_attempts = max(count * 12, 2000)
    attempts = 0

    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        if domain == "ui":
            en, zh, must, cat = _gen_ui_pair(rng)
            en_toks = estimate_tokens(en, "en")
            zh_toks = estimate_tokens(zh, "zh")
            if en_toks > 16 or zh_toks > 16:
                continue
            bucket = 32
            extra = {"ui_category": cat, "est_src_tokens": en_toks, "est_tgt_tokens": zh_toks, "chunk_id": chunk_id}
        elif domain == "entities":
            en, zh, must, sub = _gen_entities_pair(rng)
            en_toks = estimate_tokens(en, "en")
            zh_toks = estimate_tokens(zh, "zh")
            max_toks = max(en_toks, zh_toks)
            bucket = 32 if max_toks <= 32 else 64
            extra = {"subdomain": sub, "est_src_tokens": en_toks, "est_tgt_tokens": zh_toks, "chunk_id": chunk_id}
        elif domain == "dialogue":
            en, zh, scen = _gen_dialogue_pair(rng)
            en_toks = estimate_tokens(en, "en")
            zh_toks = estimate_tokens(zh, "zh")
            if en_toks > 32 or zh_toks > 32:
                continue
            must = []
            bucket = 32
            extra = {"scenario": scen, "register": "spoken_modern", "est_src_tokens": en_toks, "est_tgt_tokens": zh_toks, "chunk_id": chunk_id}
        elif domain == "tech":
            en, zh, must, sub = _gen_tech_pair(rng)
            en_toks = estimate_tokens(en, "en")
            zh_toks = estimate_tokens(zh, "zh")
            bucket = 64
            extra = {"subtopic": sub, "est_src_tokens": en_toks, "est_tgt_tokens": zh_toks, "chunk_id": chunk_id}
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        if en in seen_local:
            continue
        seen_local.add(en)

        checked += 1
        res = hfilter.check(en, zh, must_preserve=must)
        if not res.passed:
            dropped += 1
            continue

        rows.append(make_bilingual_row(en, zh, domain, bucket, must, extra))

    return rows, checked, dropped


def generate_all_domains_multiprocess(
    domain_counts: Dict[str, int],
    workers: int,
    base_seed: int,
) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
    t0 = time.perf_counter()
    tasks: List[Tuple[str, int, int, int]] = []
    chunk_id = 0

    for domain, target in domain_counts.items():
        if target <= 0:
            continue
        n_chunks = max(1, min(workers * 4, max(1, target // 500)))
        per_chunk = (target + n_chunks - 1) // n_chunks
        for i in range(n_chunks):
            chunk_seed = base_seed + chunk_id * 10007 + i * 31
            tasks.append((domain, int(per_chunk * 1.18) + 25, chunk_seed, chunk_id))
            chunk_id += 1

    per_domain_rows: Dict[str, List[Dict[str, Any]]] = {d: [] for d in domain_counts}
    global_hashes: Set[str] = set()
    total_checked = 0
    total_dropped = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_generate_chunk_worker, d, c, s, cid)
            for (d, c, s, cid) in tasks
        ]
        for fut in as_completed(futures):
            chunk_rows, checked, dropped = fut.result()
            total_checked += checked
            total_dropped += dropped
            for row in chunk_rows:
                domain = row["domain"]
                if len(per_domain_rows[domain]) >= domain_counts[domain]:
                    continue
                h = sha256_text(row["src"])
                if h in global_hashes:
                    continue
                global_hashes.add(h)
                per_domain_rows[domain].append(row)

    # Deterministic top-up if any domain fell short after global dedup
    topup_seed = base_seed + 999991
    for domain, target in domain_counts.items():
        round_num = 0
        while len(per_domain_rows[domain]) < target and round_num < 10:
            round_num += 1
            deficit = target - len(per_domain_rows[domain])
            extra, checked, dropped = _generate_chunk_worker(domain, deficit * 2 + 100, topup_seed, -round_num)
            total_checked += checked
            total_dropped += dropped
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
    q12_stats = {
        "total_checked_in_workers": total_checked,
        "total_dropped_in_workers": total_dropped,
        "worker_pass_rate": round((total_checked - total_dropped) / max(1, total_checked), 6),
    }
    return all_rows, elapsed, q12_stats


def split_stress_eval(
    rows: Sequence[Dict[str, Any]],
    slice_a_count: int = 500,
    slice_c_count: int = 500,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed + 777)
    ui_rows = [r for r in rows if r["domain"] == "ui"]
    ent_rows = [r for r in rows if r["domain"] == "entities"]
    rng.shuffle(ui_rows)
    rng.shuffle(ent_rows)

    slice_a = ui_rows[:slice_a_count]
    slice_c = ent_rows[:slice_c_count]

    slice_a_hashes = {sha256_text(r["src"]) for r in slice_a}
    slice_c_hashes = {sha256_text(r["src"]) for r in slice_c}
    eval_hashes = slice_a_hashes | slice_c_hashes

    train_rows = [r for r in rows if sha256_text(r["src"]) not in eval_hashes]
    train_hashes = {sha256_text(r["src"]) for r in train_rows}

    ov_a = len(train_hashes & slice_a_hashes)
    ov_c = len(train_hashes & slice_c_hashes)
    ov_ac = len(slice_a_hashes & slice_c_hashes)
    if ov_a or ov_c or ov_ac:
        raise RuntimeError(f"SHA-256 overlap detected! train∩A={ov_a}, train∩C={ov_c}, A∩C={ov_ac}")

    audit = {
        "train_count": len(train_rows),
        "slice_a_ui_count": len(slice_a),
        "slice_c_entities_count": len(slice_c),
        "sha256_overlap_train_vs_slice_a": ov_a,
        "sha256_overlap_train_vs_slice_c": ov_c,
        "sha256_overlap_slice_a_vs_slice_c": ov_ac,
    }
    return train_rows, slice_a, slice_c, audit


def verify_all_with_q12(
    train_rows: Sequence[Dict[str, Any]],
    slice_a: Sequence[Dict[str, Any]],
    slice_c: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Independent full-corpus Q07-Q12 verification using HeuristicFilter."""
    hf = HeuristicFilter(FilterConfig(check_must_preserve=True))
    reason_counts: Counter = Counter()
    total = 0
    passed = 0
    for split_name, split_rows in (("train", train_rows), ("slice_a", slice_a), ("slice_c", slice_c)):
        for row in split_rows:
            total += 1
            must = row.get("meta", {}).get("must_preserve", [])
            res = hf.check(row["src"], row["tgt"], must_preserve=must)
            if res.passed:
                passed += 1
            else:
                reason_counts[f"{split_name}:{res.reason}"] += 1
    return {
        "final_total_verified": total,
        "final_passed": passed,
        "final_failed": total - passed,
        "final_pass_rate": round(passed / max(1, total), 6),
        "failure_reasons": dict(reason_counts),
    }


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Multi-process zero-attribution EN<->ZH dataset generator for Pan NMT.")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--out_dir", type=str, default=".")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    domain_counts = {
        "ui": 10500,        # 10,000 train + 500 Slice A
        "entities": 8500,   # 8,000 train + 500 Slice C
        "dialogue": 14000,  # 14,000 train
        "tech": 14000,      # 14,000 train
    }

    rows, elapsed, worker_q12 = generate_all_domains_multiprocess(
        domain_counts=domain_counts,
        workers=max(1, args.workers),
        base_seed=args.seed,
    )

    unique_src = {r["src"] for r in rows}
    if len(unique_src) != len(rows):
        raise RuntimeError(f"Duplicate src detected: {len(rows) - len(unique_src)}")

    train_rows, slice_a, slice_c, split_audit = split_stress_eval(rows, 500, 500, seed=args.seed)
    final_q12 = verify_all_with_q12(train_rows, slice_a, slice_c)

    if final_q12["final_failed"] != 0:
        raise RuntimeError(f"Final verification had failures: {final_q12['failure_reasons']}")

    write_jsonl(out_dir / "synth_bilingual_46k.jsonl", train_rows)
    write_jsonl(out_dir / "eval_stress_slice_a_ui.jsonl", slice_a)
    write_jsonl(out_dir / "eval_stress_slice_c_entities.jsonl", slice_c)

    throughput = len(rows) / max(elapsed, 1e-6)
    by_domain_train = dict(sorted(Counter(r["domain"] for r in train_rows).items()))
    by_bucket_train = dict(sorted(Counter(str(r["b580_bucket"]) for r in train_rows).items(), key=lambda kv: int(kv[0])))

    manifest = {
        "workers": max(1, args.workers),
        "seed": args.seed,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_pairs_per_sec": round(throughput, 1),
        "total_unique_src": len(unique_src),
        "train_by_domain": by_domain_train,
        "train_by_b580_bucket": by_bucket_train,
        "split_audit": split_audit,
        "worker_q12_stats": worker_q12,
        "final_q12_verification": final_q12,
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
