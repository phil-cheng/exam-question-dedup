"""桌面界面：选表、查重、滑条过滤、导出。"""

from __future__ import annotations

import shutil
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk

from app.compare import CompareDialog
from app.config import AppConfig, icon_path, load_config, save_config, template_path
from app.embed import EmbedError, probe_embed
from app.excel_io import TemplateError, export_pairs
from app.pipeline import RunResult, run_dedup

DEFAULT_THRESHOLD = 0.75  # 按 Qwen3-Embedding-8B 实测校准（66 题特征集 9/9 命中）；0.6b 用户建议降到 0.60~0.65
# 下载模板 / 导出：同一套次要色，表示输入输出
_IO_BTN = {
    "fg_color": ("gray70", "gray40"),
    "hover_color": ("gray60", "gray35"),
    "text_color": ("gray15", "gray90"),
}


def _short(text: str, limit: int = 36) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


class DedupApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("试题文义查重")
        self.geometry("1120x720")
        self.minsize(900, 600)

        self.cfg: AppConfig = load_config()
        self.result: RunResult | None = None
        self.excel_path = tk.StringVar(value="")
        self.semantic_var = tk.BooleanVar(value=self.cfg.semantic_enabled)
        self.url_var = tk.StringVar(value=self.cfg.embed_base_url)
        self.model_var = tk.StringVar(value=self.cfg.embed_model)
        self.key_var = tk.StringVar(value=self.cfg.embed_api_key)
        self.threshold = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        self.status = tk.StringVar(value="请选择标准模板 Excel（须含工作表「正式题目」）")
        self.busy = False
        # 模型配置面板是否展开：仅在开启语义查重且尚未配好模型时默认展开
        self._embed_expanded = bool(self.cfg.semantic_enabled and not self.cfg.embed_enabled)
        # 当前滑条过滤后的题对；比对窗按这个顺序翻
        self._visible: list = []
        self._compare_idx: int | None = None
        self._compare_win: CompareDialog | None = None

        self._build()
        self._apply_icon()
        # CTk 初始化稍后可能把图标改回去，再刷一次
        self.after(200, self._apply_icon)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_icon(self) -> None:
        """给主窗和后续弹出窗换上产品图标，避免继续显示 Python 默认图标。"""
        path = icon_path()
        if not path.is_file():
            return
        ico = str(path)
        try:
            self.iconbitmap(ico)
        except tk.TclError:
            return
        # Windows 上 default 会传给之后新建的 Toplevel
        try:
            self.iconbitmap(default=ico)
        except tk.TclError:
            pass

    def _build(self) -> None:
        pad = {"padx": 16, "pady": 8}
        root = ctk.CTkFrame(self, fg_color="transparent")
        root.pack(fill="both", expand=True, padx=12, pady=12)

        # 窗口标题已说明用途，这里只放操作步骤
        steps = ctk.CTkFrame(root, fg_color="transparent")
        steps.pack(fill="x", padx=4, pady=(0, 8))
        step_font = ctk.CTkFont(size=13)
        for line in (
            "1、下载模板并按格式填写试题，选择 Excel 后即可直接开始查重（默认文本 BM25，无需配置）。",
            "2、若对文本查重结果不满意，可勾选「开启语义查重」配置向量模型（推荐 Qwen3-Embedding-8B）后再查重。",
            "3、查重结束后调节相似度滑轨；双击或回车打开左右比对，可用上一对 / 下一对连续复核。",
            "4、备注：系统通过题干 + 非空选项进行比较。",
        ):
            ctk.CTkLabel(
                steps, text=line, font=step_font, text_color=("gray25", "gray75"), anchor="w"
            ).pack(anchor="w", pady=1)

        # 向量配置默认折叠（仅勾选「开启语义查重」时展开），选文件紧挨开始按钮
        emb = ctk.CTkFrame(root)
        emb.pack(fill="x", **pad)

        self.sem_row = ctk.CTkFrame(emb, fg_color="transparent")
        self.sem_row.pack(fill="x", padx=8, pady=(10, 10))
        self.chk_semantic = ctk.CTkCheckBox(
            self.sem_row,
            text="开启语义查重",
            variable=self.semantic_var,
            command=self._on_toggle_semantic,
            width=130,
        )
        self.chk_semantic.pack(side="left")
        self.lbl_sem_hint = ctk.CTkLabel(
            self.sem_row,
            text="",
            text_color=("gray40", "gray65"),
            anchor="w",
        )
        self.lbl_sem_hint.pack(side="left", padx=(8, 0))
        # 开启语义查重后提供手动折叠/展开模型配置的按钮，减少查重时的视觉干扰
        self.btn_toggle_cfg = ctk.CTkButton(
            self.sem_row,
            text="展开配置 ▼",
            width=96,
            height=26,
            command=self._on_toggle_embed_panel,
            **_IO_BTN,
        )

        # 模型配置子面板：随语义开关折叠 / 展开
        self.embed_panel = ctk.CTkFrame(emb, fg_color="transparent")

        url_row = ctk.CTkFrame(self.embed_panel, fg_color="transparent")
        url_row.pack(fill="x", padx=8, pady=(4, 4))
        ctk.CTkLabel(url_row, text="向量服务 URL", width=100, anchor="w").pack(side="left")
        ctk.CTkEntry(
            url_row,
            textvariable=self.url_var,
            placeholder_text="http://127.0.0.1:11434/v1 或 https://api.siliconflow.cn/v1",
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

        mk_row = ctk.CTkFrame(self.embed_panel, fg_color="transparent")
        mk_row.pack(fill="x", padx=8, pady=(4, 4))
        ctk.CTkLabel(mk_row, text="模型", width=100, anchor="w").pack(side="left")
        ctk.CTkEntry(
            mk_row, textvariable=self.model_var, placeholder_text="qwen3-embedding:0.6b", width=220
        ).pack(side="left", padx=(6, 16))
        ctk.CTkLabel(mk_row, text="API Key").pack(side="left")
        ctk.CTkEntry(
            mk_row,
            textvariable=self.key_var,
            placeholder_text="在线服务必填，本地可空",
            show="*",
            width=240,
        ).pack(side="left", padx=(6, 0))

        btn_row = ctk.CTkFrame(self.embed_panel, fg_color="transparent")
        btn_row.pack(fill="x", padx=8, pady=(0, 10))
        # 与上一行「模型」标签齐平，窄窗口也不挤掉输入框
        ctk.CTkLabel(btn_row, text="", width=100).pack(side="left")
        self.btn_test = ctk.CTkButton(
            btn_row, text="连接测试", width=90, command=self._test_conn, **_IO_BTN
        )
        self.btn_test.pack(side="left", padx=(6, 0))
        self.btn_save = ctk.CTkButton(btn_row, text="保存配置", width=90, command=self._save_cfg)
        self.btn_save.pack(side="left", padx=(8, 0))
        self.btn_clear = ctk.CTkButton(
            btn_row, text="清空配置", width=90, command=self._clear_cfg, **_IO_BTN
        )
        self.btn_clear.pack(side="left", padx=(8, 0))

        # 按当前开关状态决定初始是否展开模型配置
        self._apply_semantic_panel()

        file_row = ctk.CTkFrame(root)
        file_row.pack(fill="x", **pad)
        ctk.CTkButton(
            file_row,
            text="下载模板",
            width=110,
            command=self._download_template,
            **_IO_BTN,
        ).pack(side="left", padx=8, pady=10)
        ctk.CTkButton(file_row, text="选择 Excel", width=110, command=self._pick_file).pack(
            side="left", padx=(0, 8), pady=10
        )
        ctk.CTkEntry(file_row, textvariable=self.excel_path).pack(
            side="left", fill="x", expand=True, padx=(0, 8), pady=10
        )

        # 查重动作和阈值过滤同一色块
        action = ctk.CTkFrame(root)
        action.pack(fill="x", **pad)

        run_row = ctk.CTkFrame(action, fg_color="transparent")
        run_row.pack(fill="x", padx=8, pady=(10, 4))
        self.btn_run = ctk.CTkButton(
            run_row,
            text="开始查重",
            width=120,
            command=self._start,
            fg_color=("#2FA572", "#2FA572"),
            hover_color=("#258c60", "#258c60"),
        )
        self.btn_run.pack(side="left")
        self.progress = ctk.CTkProgressBar(run_row, width=280)
        self.progress.pack(side="left", padx=12)
        self.progress.set(0)
        ctk.CTkLabel(run_row, textvariable=self.status).pack(
            side="left", padx=4, fill="x", expand=True
        )

        filt = ctk.CTkFrame(action, fg_color="transparent")
        filt.pack(fill="x", padx=8, pady=(4, 10))
        ctk.CTkLabel(filt, text="相似度 ≥").pack(side="left")
        self.lbl_th = ctk.CTkLabel(filt, text="75%", width=48)
        self.lbl_th.pack(side="left")
        self.slider = ctk.CTkSlider(
            filt,
            from_=0.50,
            to=0.99,
            number_of_steps=49,
            variable=self.threshold,
            command=self._on_slide,
            width=360,
        )
        self.slider.pack(side="left", padx=8)
        self.lbl_hit = ctk.CTkLabel(filt, text="命中 0 对")
        self.lbl_hit.pack(side="left", padx=8)
        self.btn_export = ctk.CTkButton(
            filt,
            text="导出当前结果",
            width=120,
            command=self._export,
            state="disabled",
            **_IO_BTN,
        )
        self.btn_export.pack(side="right")

        table = ctk.CTkFrame(root)
        table.pack(fill="both", expand=True, padx=16, pady=(4, 8))
        cols = (
            "seq",
            "score",
            "code_a",
            "code_b",
            "type_a",
            "type_b",
            "stem_a",
            "stem_b",
            "opt_a",
            "opt_b",
            "row_a",
            "row_b",
        )
        self.tree = ttk.Treeview(table, columns=cols, show="headings", height=16)
        headings = {
            "seq": "序号",
            "score": "相似度",
            "code_a": "编号A",
            "code_b": "编号B",
            "type_a": "题型A",
            "type_b": "题型B",
            "stem_a": "题干A",
            "stem_b": "题干B",
            "opt_a": "选项A",
            "opt_b": "选项B",
            "row_a": "原表行A",
            "row_b": "原表行B",
        }
        widths = {
            "seq": 50,
            "score": 72,
            "code_a": 80,
            "code_b": 80,
            "type_a": 72,
            "type_b": 72,
            "stem_a": 300,
            "stem_b": 300,
            "opt_a": 180,
            "opt_b": 180,
            "row_a": 72,
            "row_b": 72,
        }
        for key, title in headings.items():
            self.tree.heading(key, text=title)
            self.tree.column(key, width=widths[key], minwidth=widths[key], stretch=False, anchor="w")
        yscroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        table.grid_rowconfigure(0, weight=1)
        table.grid_columnconfigure(0, weight=1)
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=(8, 0))
        yscroll.grid(row=0, column=1, sticky="ns", pady=(8, 0), padx=(0, 8))
        xscroll.grid(row=1, column=0, sticky="ew", padx=(8, 0), pady=(0, 8))

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=26, font=("Microsoft YaHei UI", 10))
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))
        self.tree.bind("<Double-1>", self._on_tree_open)
        self.tree.bind("<Return>", self._on_tree_open)

    def _has_form_embed_cfg(self) -> bool:
        """当前表单是否已填写向量服务 URL 和模型名。"""
        return bool(self.url_var.get().strip() and self.model_var.get().strip())

    def _apply_semantic_panel(self) -> None:
        """根据语义查重开关与手动折叠状态，更新配置面板、折叠按钮与提示文案。"""
        enabled = bool(self.semantic_var.get())
        if not enabled:
            self._embed_expanded = False
            self.embed_panel.pack_forget()
            self.btn_toggle_cfg.pack_forget()
            self.sem_row.pack_configure(pady=(10, 10))
            self.lbl_sem_hint.configure(
                text="默认使用文本（BM25）查重；若效果不满意，可勾选开启并配置向量模型"
            )
            return

        # 语义查重已开启：右侧常驻手动折叠/展开按钮
        self.btn_toggle_cfg.pack(side="right")
        model_name = self.model_var.get().strip()
        if self._embed_expanded:
            self.btn_toggle_cfg.configure(text="收起配置 ▲")
            self.sem_row.pack_configure(pady=(10, 4))
            self.lbl_sem_hint.configure(text="关闭后切回文本（BM25），已填向量配置会保留")
            self.embed_panel.pack(fill="x")
        else:
            self.btn_toggle_cfg.configure(text="展开配置 ▼")
            self.embed_panel.pack_forget()
            self.sem_row.pack_configure(pady=(10, 10))
            if self._has_form_embed_cfg():
                self.lbl_sem_hint.configure(
                    text=f"当前模型：{model_name}（配置已折叠，查重将走语义）"
                )
            else:
                self.lbl_sem_hint.configure(text="尚未配置向量模型，请点击右侧「展开配置」填写")

    def _on_toggle_embed_panel(self) -> None:
        """手动折叠或展开模型配置区域。"""
        if not self.semantic_var.get():
            return
        self._embed_expanded = not self._embed_expanded
        self._apply_semantic_panel()

    def _on_toggle_semantic(self) -> None:
        """切换语义查重开关：未配模型时自动展开，已配模型时保持折叠；关闭时记住开关状态。"""
        enabled = bool(self.semantic_var.get())
        if enabled:
            # 尚未填好 URL+模型时自动展开方便填写；已填好则保持折叠避免干扰
            self._embed_expanded = not self._has_form_embed_cfg()
        else:
            self._embed_expanded = False
            if self.cfg.semantic_enabled:
                # 折叠后不再显示保存按钮，直接把关闭状态写入已保存配置（不动未保存的输入框内容）
                self.cfg.semantic_enabled = False
                try:
                    save_config(self.cfg)
                except OSError:
                    pass
        self._apply_semantic_panel()

    def _sync_cfg_from_form(self) -> None:
        self.cfg.semantic_enabled = bool(self.semantic_var.get())
        self.cfg.embed_base_url = self.url_var.get().strip()
        self.cfg.embed_model = self.model_var.get().strip()
        self.cfg.embed_api_key = self.key_var.get().strip()

    def _set_cfg_btns(self, state: str) -> None:
        self.chk_semantic.configure(state=state)
        self.btn_test.configure(state=state)
        self.btn_save.configure(state=state)
        self.btn_clear.configure(state=state)

    def _form_embed_fields(self) -> tuple[str, str, str]:
        return (
            self.url_var.get().strip(),
            self.model_var.get().strip(),
            self.key_var.get().strip(),
        )

    def _test_conn(self) -> None:
        """只探测当前表单里的接口，不写 config.json。"""
        if self.busy:
            messagebox.showwarning("请稍候", "正在处理，请完成后再测试连接。")
            return
        url, model, key = self._form_embed_fields()
        if not url or not model:
            messagebox.showwarning("配置不完整", "请先填写向量服务 URL 和模型名。")
            return
        self.busy = True
        self.btn_run.configure(state="disabled")
        self._set_cfg_btns("disabled")
        self.status.set("正在测试向量服务…")
        threading.Thread(target=self._test_conn_worker, args=(url, model, key), daemon=True).start()

    def _test_conn_worker(self, url: str, model: str, key: str) -> None:
        try:
            dim = probe_embed(url, model, key)
        except EmbedError as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: self._test_conn_done(False, m))
            return
        except Exception as exc:  # noqa: BLE001
            msg = f"测试失败：{exc}"
            self.after(0, lambda m=msg: self._test_conn_done(False, m))
            return
        self.after(0, lambda d=dim: self._test_conn_done(True, f"向量服务可用，维度 {d}。"))

    def _test_conn_done(self, ok: bool, detail: str) -> None:
        self.busy = False
        self.btn_run.configure(state="normal")
        self._set_cfg_btns("normal")
        if ok:
            self.status.set("连接测试通过")
            messagebox.showinfo(
                "连接成功",
                f"{detail}\n配置尚未保存，确认无误后请点「保存配置」。",
            )
            return
        self.status.set("连接测试失败")
        messagebox.showerror("连接失败", f"{detail}\n\n请检查地址、模型或 API Key。")

    def _save_cfg(self) -> None:
        if self.busy:
            messagebox.showwarning("请稍候", "正在处理，请完成后再保存配置。")
            return
        self._sync_cfg_from_form()
        # 关掉语义：保留向量字段原样写入，不连服务验证
        if not self.cfg.semantic_enabled:
            self._write_cfg(
                "已保存",
                "语义查重已关闭，查重将只使用文本（BM25）。向量配置已保留，可随时重新开启。",
            )
            return
        url = self.cfg.embed_base_url
        model = self.cfg.embed_model
        # 三项都空：纯文本模式，直接存
        if not url and not model and not self.cfg.embed_api_key:
            self._write_cfg("已保存", "未配置向量服务，查重将只使用文本相似度。")
            return
        if not url or not model:
            messagebox.showwarning(
                "配置不完整",
                "请同时填写向量服务 URL 和模型名；若只用文本查重，可关闭语义查重或点「清空配置」。",
            )
            return
        self.busy = True
        self.btn_run.configure(state="disabled")
        self._set_cfg_btns("disabled")
        self.status.set("正在验证向量服务…")
        threading.Thread(target=self._validate_and_save, daemon=True).start()

    def _validate_and_save(self) -> None:
        try:
            dim = probe_embed(
                self.cfg.embed_base_url, self.cfg.embed_model, self.cfg.embed_api_key
            )
        except EmbedError as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: self._save_failed(m))
            return
        except Exception as exc:  # noqa: BLE001
            msg = f"验证失败：{exc}"
            self.after(0, lambda m=msg: self._save_failed(m))
            return
        self.after(0, lambda d=dim: self._save_ok(d))

    def _save_ok(self, dim: int) -> None:
        self.busy = False
        self.btn_run.configure(state="normal")
        self._set_cfg_btns("normal")
        self._write_cfg("验证通过，已保存", f"向量服务可用，维度 {dim}。")
        # 验证保存通过后自动收起配置面板，减少后续查重干扰
        self._embed_expanded = False
        self._apply_semantic_panel()
        self.status.set("向量服务验证通过")

    def _save_failed(self, msg: str) -> None:
        self.busy = False
        self.btn_run.configure(state="normal")
        self._set_cfg_btns("normal")
        self.status.set("向量服务验证失败，未保存")
        messagebox.showerror("无法保存", f"{msg}\n\n配置未写入，请检查地址、模型或 API Key。")

    def _write_cfg(self, title: str, body: str) -> None:
        try:
            save_config(self.cfg)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        messagebox.showinfo(title, body)

    def _clear_cfg(self) -> None:
        if self.busy:
            messagebox.showwarning("请稍候", "正在处理，请完成后再清空。")
            return
        self.semantic_var.set(False)
        self.url_var.set("")
        self.model_var.set("")
        self.key_var.set("")
        self._apply_semantic_panel()
        self._sync_cfg_from_form()
        self._write_cfg("已清空", "向量配置已清空并关闭语义查重，当前将使用文本（BM25）查重。")
        self.status.set("向量配置已清空")

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择试题 Excel",
            filetypes=[("Excel", "*.xls *.xlsx"), ("所有文件", "*.*")],
        )
        if path:
            self.excel_path.set(path)

    def _download_template(self) -> None:
        """把内置 template.xls 另存到用户指定位置。"""
        src = template_path()
        if not src.is_file():
            messagebox.showerror("找不到模板", "程序未附带 template.xls，请重新打包或放到程序目录。")
            return
        dest = filedialog.asksaveasfilename(
            title="保存试题模板",
            defaultextension=".xls",
            initialfile="试题导入模板.xls",
            filetypes=[("Excel 97-2003", "*.xls"), ("所有文件", "*.*")],
        )
        if not dest:
            return
        try:
            shutil.copy2(src, dest)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        messagebox.showinfo("已保存", dest)

    def _on_slide(self, _value=None) -> None:
        th = float(self.threshold.get())
        self.lbl_th.configure(text=f"{th:.0%}")
        self._refresh_table()

    def _start(self) -> None:
        if self.busy:
            return
        path = self.excel_path.get().strip()
        if not path:
            messagebox.showwarning("提示", "请先选择 Excel 文件。")
            return
        self._sync_cfg_from_form()
        self.busy = True
        self.btn_run.configure(state="disabled")
        self.btn_export.configure(state="disabled")
        self._set_cfg_btns("disabled")
        self._close_compare()
        self.progress.set(0)
        self.status.set("正在查重…")
        threading.Thread(target=self._worker, args=(path,), daemon=True).start()

    def _worker(self, path: str) -> None:
        try:
            result = run_dedup(path, self.cfg, on_progress=self._progress_from_thread)
        except TemplateError as exc:
            msg = str(exc)
            self.after(0, lambda m=msg: self._fail(m))
            return
        except Exception as exc:  # noqa: BLE001 — 界面线程需要兜底
            msg = f"查重失败：{exc}"
            self.after(0, lambda m=msg: self._fail(m))
            return
        self.after(0, lambda r=result: self._ok(r))

    def _progress_from_thread(self, msg: str, cur: int, total: int) -> None:
        def apply() -> None:
            self.status.set(msg if not total else f"{msg}  {cur}/{total}")
            if total > 0:
                self.progress.set(cur / total)
            else:
                self.progress.set(0.15)

        self.after(0, apply)

    def _fail(self, msg: str) -> None:
        self.busy = False
        self.btn_run.configure(state="normal")
        self._set_cfg_btns("normal")
        self.progress.set(0)
        self.status.set(msg)
        messagebox.showerror("无法查重", msg)

    def _ok(self, result: RunResult) -> None:
        self.busy = False
        self.btn_run.configure(state="normal")
        self._set_cfg_btns("normal")
        self.progress.set(1)
        self.result = result
        mode = "语义（余弦）" if result.has_vectors else "仅文本（BM25）"
        extra = ""
        if result.fallback_reason:
            extra = f"（向量失败已回退：{result.fallback_reason}）"
            messagebox.showwarning("已回退到 BM25", result.fallback_reason)
        self.status.set(f"完成 · {mode} 比较· 共 {len(result.questions)} 题 {extra}")
        self._refresh_table()

    def _refresh_table(self) -> None:
        keep_key = self._current_pair_key()
        for item in self.tree.get_children():
            self.tree.delete(item)
        if not self.result:
            self._visible = []
            self.lbl_hit.configure(text="命中 0 对")
            self.btn_export.configure(state="disabled")
            self._close_compare()
            return
        th = float(self.threshold.get())
        rows = self.result.scored(th)
        self._visible = rows
        qs = self.result.questions
        for seq, (pair, score) in enumerate(rows, start=1):
            a, b = qs[pair.i], qs[pair.j]
            self.tree.insert(
                "",
                "end",
                iid=str(seq - 1),
                values=(
                    seq,
                    f"{score:.2%}",
                    a.code,
                    b.code,
                    a.qtype,
                    b.qtype,
                    _short(a.stem, 40),
                    _short(b.stem, 40),
                    _short(a.option_summary, 48),
                    _short(b.option_summary, 48),
                    a.excel_row,
                    b.excel_row,
                ),
            )
        self.lbl_hit.configure(text=f"命中 {len(rows)} 对")
        self.btn_export.configure(state="normal" if rows else "disabled")
        if self._compare_win_alive():
            self._sync_compare_after_filter(keep_key)

    def _export(self) -> None:
        if not self.result:
            return
        th = float(self.threshold.get())
        rows = self.result.scored(th)
        if not rows:
            messagebox.showinfo("无结果", "当前阈值下没有题对。")
            return
        src = Path(self.excel_path.get().strip())
        stem = src.stem or "导出"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = filedialog.asksaveasfilename(
            title="导出查重结果",
            defaultextension=".xlsx",
            initialfile=f"{stem}-查重结果-{stamp}.xlsx",
            initialdir=str(src.parent) if src.parent.is_dir() else None,
            filetypes=[("Excel", "*.xlsx")],
        )
        if not dest:
            return
        try:
            export_pairs(
                dest,
                self.result.questions,
                [p for p, _ in rows],
                [s for _, s in rows],
            )
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        messagebox.showinfo("已导出", dest)

    def _on_tree_open(self, _event=None) -> str | None:
        sel = self.tree.selection()
        if not sel:
            return "break"
        try:
            idx = int(sel[0])
        except ValueError:
            return "break"
        self._show_compare(idx)
        return "break"

    def _current_pair_key(self) -> tuple[int, int] | None:
        if self._compare_idx is None or not self._visible:
            return None
        if not (0 <= self._compare_idx < len(self._visible)):
            return None
        pair = self._visible[self._compare_idx][0]
        return (pair.i, pair.j)

    def _compare_win_alive(self) -> bool:
        win = self._compare_win
        return win is not None and bool(win.winfo_exists())

    def _sync_compare_after_filter(self, keep_key: tuple[int, int] | None) -> None:
        if not self._visible:
            self._close_compare()
            return
        idx = 0
        if keep_key is not None:
            for i, (pair, _) in enumerate(self._visible):
                if (pair.i, pair.j) == keep_key:
                    idx = i
                    break
            else:
                idx = min(self._compare_idx or 0, len(self._visible) - 1)
        self._show_compare(idx, raise_window=False)

    def _show_compare(self, idx: int, *, raise_window: bool = True) -> None:
        if not self.result or not self._visible:
            return
        if not (0 <= idx < len(self._visible)):
            return
        self._compare_idx = idx
        pair, score = self._visible[idx]
        a = self.result.questions[pair.i]
        b = self.result.questions[pair.j]
        if not self._compare_win_alive():
            self._compare_win = CompareDialog(
                self,
                on_prev=self._compare_prev,
                on_next=self._compare_next,
                on_close=self._on_compare_closed,
            )
        assert self._compare_win is not None
        self._compare_win.render(
            idx + 1, len(self._visible), score, a, b, raise_window=raise_window
        )
        iid = str(idx)
        if self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)

    def _compare_prev(self) -> None:
        if self._compare_idx is None or self._compare_idx <= 0:
            return
        self._show_compare(self._compare_idx - 1)

    def _compare_next(self) -> None:
        if self._compare_idx is None or self._compare_idx >= len(self._visible) - 1:
            return
        self._show_compare(self._compare_idx + 1)

    def _on_compare_closed(self) -> None:
        self._compare_win = None
        self._compare_idx = None

    def _close_compare(self) -> None:
        win = self._compare_win
        self._compare_win = None
        self._compare_idx = None
        if win is not None and win.winfo_exists():
            win.destroy()

    def _on_close(self) -> None:
        self._close_compare()
        self.destroy()


def run() -> None:
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")
    app = DedupApp()
    app.mainloop()
