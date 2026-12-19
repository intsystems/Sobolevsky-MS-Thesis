"""Local PDF-to-outline editor. Run with Python and requirements-editor.txt."""

import json
import sys
import tkinter as tk
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace
from textwrap import shorten
from tkinter import filedialog, messagebox, ttk
from tkinter.font import Font
from uuid import uuid4
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import pymupdf
from pdf_text import document_segments, paper_title
from summary_formats import load_summary, node, save_summary

OUTLINES = Path(__file__).resolve().parent / "outlines"
INK, TEAL, PAPER = "#20332f", "#097562", "#fafbf8"


def walk(item, parent=None, depth=0, visible_only=False):
    """Yield outline nodes with their parent and depth in display order."""
    yield item, parent, depth
    if visible_only and item.get("collapsed"):
        return
    for child in item["children"]:
        yield from walk(child, item, depth + 1, visible_only)


def work_area(window):
    """Return desktop coordinates, including negative origins on secondary monitors."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("monitor", wintypes.RECT),
                ("work", wintypes.RECT),
                ("flags", wintypes.DWORD),
            ]

        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HANDLE
        user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
        monitor = user32.MonitorFromWindow(window.winfo_id(), 2)  # nearest monitor
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            rect = info.work
            return rect.left, rect.top, rect.right, rect.bottom
    x, y = window.winfo_vrootx(), window.winfo_vrooty()
    return x, y, x + window.winfo_vrootwidth(), y + window.winfo_vrootheight()


def scale_factor(local, root_delta, current=1.0):
    """Widget points per screen pixel, from one axis of a real pointer event."""
    if abs(root_delta) > 2 and abs(local) > 2:
        return local / root_delta
    return current


def screen_to_local(root, origin, factor):
    """Map a screen pixel onto a widget axis. A factor of 1 leaves Windows unchanged."""
    return (root - origin) * factor


def preview_origin(px, py, width, height, left, top, right, bottom, gap_x=15, gap_y=18):
    """Return a screen position for the drag preview that does not cover the pointer."""
    candidates = (
        (px + gap_x, py + gap_y),
        (px - width - gap_x, py + gap_y),
        (px + gap_x, py - height - gap_y),
        (px - width - gap_x, py - height - gap_y),
    )

    def covers(x, y):
        return x <= px < x + width and y <= py < y + height

    def fits(x, y):
        return left <= x and top <= y and x + width <= right and y + height <= bottom

    for x, y in candidates:
        if fits(x, y) and not covers(x, y):
            return int(x), int(y)
    for x, y in candidates:
        if not covers(x, y):
            return int(x), int(y)
    return int(px + gap_x), int(py + gap_y)


def sentence_dialog(parent, title, initial=""):
    """Edit wrapped sentence text and return the saved value or None on cancel."""
    dialog = tk.Toplevel(parent)
    dialog.withdraw()
    dialog.title(title)
    dialog.transient(parent)
    dialog.resizable(True, True)
    body = ttk.Frame(dialog, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="Sentence").pack(anchor="w")
    field = tk.Text(
        body, width=72, height=5, wrap="word", undo=True, padx=8, pady=8, font=("Segoe UI", 11)
    )
    buttons = ttk.Frame(body)
    buttons.pack(side="bottom", fill="x", pady=(8, 0))
    scroll = ttk.Scrollbar(body, command=field.yview)
    scroll.pack(side="right", fill="y")
    field.configure(yscrollcommand=scroll.set)
    field.pack(fill="both", expand=True)
    field.insert("1.0", initial)
    result = None
    line_height = Font(font=field["font"]).metrics("linespace")

    def fit(event=None):
        if not field.winfo_ismapped():
            return
        count = field.count("1.0", "end-1c", "displaylines")
        lines = 1 + (count[0] if count else 0)
        extra = lines * line_height + 22 - field.winfo_height()
        room = work_area(dialog)[3] - dialog.winfo_rooty() - 16
        height = min(room, dialog.winfo_height() + extra)
        if extra > 0 and height > dialog.winfo_height():
            dialog.geometry(f"{dialog.winfo_width()}x{height}")

    def save(event=None):
        nonlocal result
        result = field.get("1.0", "end-1c").strip()
        dialog.destroy()
        return "break"

    ttk.Button(buttons, text="Save", command=save).pack(side="right")
    ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right", padx=6)

    def changed(event):
        if field.edit_modified():
            field.edit_modified(False)
            field.after_idle(fit)

    field.edit_modified(False)
    field.bind("<<Modified>>", changed)
    field.bind("<Configure>", lambda e: field.after_idle(fit))
    field.bind("<Control-Return>", save)
    if parent.tk.call("tk", "windowingsystem") == "aqua":
        field.bind("<Command-Return>", save)
    dialog.bind("<Escape>", lambda e: dialog.destroy())
    dialog.update_idletasks()
    left, top, right, bottom = work_area(parent)
    width = min(dialog.winfo_reqwidth(), right - left - 24)
    height = min(dialog.winfo_reqheight(), bottom - top - 56)
    x = parent.winfo_rootx() + (parent.winfo_width() - width) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - height) // 2
    x = max(left, min(x, right - width - 16))
    y = max(top, min(y, bottom - height - 48))
    # Explicit '+' specifies an absolute origin even for negative coordinates.
    dialog.geometry(f"{width}x{height}+{x}+{y}")
    dialog.deiconify()
    dialog.wait_visibility()
    fit()
    field.mark_set("insert", "end-1c")
    field.focus_set()
    dialog.grab_set()
    parent.wait_window(dialog)
    return result


class Editor:
    """Coordinate the PDF reader, editable outline, and working-copy lifecycle."""

    def __init__(self, window, path=None):
        """Build the two panes and optionally open a source PDF."""
        self.window = window
        self.doc = self.root = self.selected = self.savepath = None
        self.pdf_path = None
        self.saved_content = None
        self.page = 0
        self.segments = []
        self.hovered = None
        self.continuous = tk.BooleanVar(value=False)
        self.photos = {}
        self.used_sources = set()
        self.used_text = set()
        self.zoom = 1.35
        self.preview = None
        self.drag_poll = None
        self.drag_position = None
        self.drag = None
        self.drag_bindings = False
        self.factor_x = 1.0
        self.factor_y = 1.0
        self.rows = []
        self.history = []
        window.title("Hierarchize")
        window.geometry("1260x800")
        files = ttk.Frame(window, padding=(8, 5))
        files.pack(fill="x")
        for label, action in [
            ("Open PDF…", self.open_pdf),
            ("Open summary…", self.open_summary),
            ("Save summary as…", self.save_as),
        ]:
            ttk.Button(files, text=label, command=action).pack(side="left", padx=2)
        self.filename = tk.StringVar()
        ttk.Label(files, textvariable=self.filename, padding=(12, 0)).pack(side="left")
        panes = ttk.Panedwindow(window, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        self.status = tk.StringVar(
            value="Drag onto a row for a child, or to its upper or lower edge for a sibling."
        )
        ttk.Label(window, textvariable=self.status, padding=6).pack(fill="x", side="bottom")
        bar = ttk.Frame(left, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Outline", font=("Segoe UI", 14, "bold")).pack(side="left")
        for label, action in [
            ("+ Child", lambda: self.manual("child")),
            ("+ Sibling", lambda: self.manual("after")),
            ("Edit", self.edit),
            ("Delete", self.delete),
            ("Undo", self.undo),
        ]:
            ttk.Button(bar, text=label, width=len(label) + 1, command=action).pack(
                side="left", padx=2
            )
        self.tree = self.canvas(left, PAPER)
        bar = ttk.Frame(right, padding=6)
        bar.pack(fill="x")
        self.counter = tk.StringVar()
        ttk.Button(bar, text="Help", width=6, command=self.help).pack(side="right")
        for label, action in [
            ("Previous", lambda: self.turn(-1)),
            ("Next", lambda: self.turn(1)),
            ("−", lambda: self.resize(-0.15)),
            ("+", lambda: self.resize(0.15)),
        ]:
            ttk.Button(bar, text=label, width=len(label) + 1, command=action).pack(side="left")
        ttk.Label(bar, textvariable=self.counter, padding=6).pack(side="left")
        self.pdf = self.canvas(right, "#dae1dc", horizontal=True)
        ttk.Checkbutton(bar, text="Continuous", variable=self.continuous, command=self.render).pack(
            side="left"
        )
        scrollbar_update = self.pdf.cget("yscrollcommand")

        def scrolled(first, last):
            self.pdf.tk.call(scrollbar_update, first, last)
            self.refresh_pages()

        self.pdf.configure(yscrollcommand=scrolled)
        self.pdf.bind("<Button-3>", self.copy_menu)
        if window.tk.call("tk", "windowingsystem") == "aqua":
            self.pdf.bind("<Button-2>", self.copy_menu)
            self.pdf.bind("<Control-Button-1>", self.copy_menu)
        self.pdf.bind("<Motion>", self.hover)
        self.tree.bind("<Motion>", self.note_scale)
        self.pdf.bind("<Configure>", lambda event: self.update_scroll_bounds())
        self.tree.bind("<Configure>", lambda e: self.draw_tree())
        for canvas in (self.pdf, self.tree):
            canvas.bind("<ButtonPress-1>", self.press)
        window.bind("<Escape>", lambda e: self.end_drag())
        for pane in (self.pdf, self.tree):
            pane.bind("<Double-1>", self.double_click)
        self.render()
        if path:
            self.open_pdf(path)
        window.protocol("WM_DELETE_WINDOW", self.close)
        sash_placed = False
        sash_retry_used = False
        sash_pending = False

        def place_initial_sash(event=None):
            """Set the outline pane once it has a real width, and never again."""
            nonlocal sash_placed, sash_retry_used, sash_pending
            if sash_placed or sash_pending:
                return
            # Child windows also synthesize Map events; only the toplevel counts.
            if event is not None and event.widget is not window:
                return
            width = window.winfo_width()
            position = width * 45 // 100
            ready = (
                window.winfo_ismapped()
                and width > 1
                and panes.winfo_width() > 1
                and position > 0
            )
            if not ready:
                if not sash_retry_used:
                    sash_retry_used = True
                    window.after(50, place_initial_sash)
                return
            sash_pending = True

            def commit():
                nonlocal sash_placed, sash_pending, sash_retry_used
                sash_pending = False
                if sash_placed:
                    return
                current = window.winfo_width()
                spot = current * 45 // 100
                if (
                    not window.winfo_ismapped()
                    or current <= 1
                    or panes.winfo_width() <= 1
                    or spot <= 0
                ):
                    if not sash_retry_used:
                        sash_retry_used = True
                        window.after(50, place_initial_sash)
                    return
                panes.sashpos(0, spot)
                # A panedwindow that has not finished layout ignores the position.
                if panes.sashpos(0) > 0:
                    sash_placed = True
                elif not sash_retry_used:
                    sash_retry_used = True
                    window.after(50, place_initial_sash)

            window.after_idle(commit)

        window.bind("<Map>", place_initial_sash, add="+")
        window.after_idle(place_initial_sash)

    formats = [("JSON hierarchy", "*.json"), ("Markdown list", "*.md"), ("XMind map", "*.xmind")]

    def save_as(self):
        """Export the full outline and mark its current content as saved on success."""
        if self.root is None:
            self.status.set("Open a PDF or summary first.")
            return False
        name = filedialog.asksaveasfilename(
            parent=self.window,
            title="Save summary as",
            initialdir=OUTLINES,
            initialfile=self.pdf_path.stem if self.pdf_path else "Summary",
            defaultextension=".json",
            filetypes=self.formats,
        )
        if not name:
            return False
        try:
            save_summary(Path(name), self.root)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Could not save summary", str(exc), parent=self.window)
            return False
        self.saved_content = self.content_snapshot()
        self.status.set("Saved " + name)
        return True

    def content_snapshot(self):
        """Serialize editable content for comparison with the last explicit save."""
        # Folding is a reading preference. Compare the full ordered tree, including hidden nodes.
        return json.dumps(
            [
                (depth, {k: v for k, v in item.items() if k not in ("children", "collapsed")})
                for item, _, depth in walk(self.root)
            ],
            sort_keys=True,
        )

    def may_replace(self):
        """Return whether the current outline can be closed or replaced."""
        if self.root is None or self.content_snapshot() == self.saved_content:
            return True
        answer = messagebox.askyesnocancel(
            "Hierarchize", "Save the current summary before continuing?", parent=self.window
        )
        return answer is False or (answer is True and self.save_as())

    def reset_outline(self, root, base):
        """Start an editing session with a fresh undo history and autosave path."""
        self.end_drag()
        self.root = self.selected = root
        self.saved_content = self.content_snapshot()
        self.history.clear()
        stem = base.stem.removesuffix(".outline")
        self.savepath = OUTLINES / f"{stem}.{uuid4().hex[:8]}.outline.json"
        self.draw_tree()
        self.tree.yview_moveto(0)

    def open_pdf(self, path=None):
        """Load a PDF and attach it to an existing standalone outline or start a new one."""
        name = path or filedialog.askopenfilename(
            parent=self.window, title="Open source PDF", filetypes=[("PDF document", "*.pdf")]
        )
        if not name or not self.may_replace():
            return
        path = Path(name)
        doc = None
        try:
            doc = pymupdf.open(path)
            if doc.needs_pass or not doc.is_pdf or not len(doc):
                raise ValueError("Choose an unlocked PDF with at least one page.")
            title = paper_title(doc, path)
            segments = document_segments(doc)
        except (OSError, ValueError, RuntimeError) as exc:
            if doc is not None:
                doc.close()
            messagebox.showerror("Could not open PDF", str(exc), parent=self.window)
            return
        attach = self.doc is None and self.root is not None
        if self.doc is not None:
            self.doc.close()
        self.doc, self.pdf_path, self.segments, self.page = doc, path, segments, 0
        if not attach:
            self.reset_outline(node(title), path)
        self.filename.set(path.name)
        self.update_used_segments()
        self.render()
        self.status.set("Drag PDF segments into the outline, or open an existing summary.")

    def open_summary(self):
        """Load an outline while retaining the currently displayed PDF."""
        name = filedialog.askopenfilename(
            parent=self.window,
            title="Open summary",
            filetypes=[("Hierarchical summaries", "*.md *.markdown *.json *.xmind"), *self.formats],
        )
        if not name or not self.may_replace():
            return
        path = Path(name)
        try:
            root = load_summary(path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            BadZipFile,
            ParseError,
        ) as exc:
            messagebox.showerror("Could not open summary", str(exc), parent=self.window)
            return
        self.reset_outline(root, path)
        self.update_used_segments(refresh=True)
        self.status.set("Opened " + path.name)
        # File dialogs on X11 often consume the canvas Expose, so paint again once idle.
        self.window.after_idle(self.expose_tree)

    def close(self):
        """Prompt for outstanding changes before releasing the document and window."""
        if self.may_replace():
            if self.doc is not None:
                self.doc.close()
            self.window.destroy()

    @staticmethod
    def canvas(parent, background, horizontal=False):
        """Create a scrollable pane with native wheel bindings."""
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        c = tk.Canvas(frame, bg=background, highlightthickness=0)
        v = ttk.Scrollbar(frame, command=c.yview)
        v.pack(side="right", fill="y")
        c.configure(yscrollcommand=v.set)
        if horizontal:
            h = ttk.Scrollbar(frame, orient="horizontal", command=c.xview)
            h.pack(side="bottom", fill="x")
            c.configure(xscrollcommand=h.set)
        c.pack(fill="both", expand=True)
        system = c.tk.call("tk", "windowingsystem")
        if system == "x11":
            c.bind("<Button-4>", lambda e: c.yview_scroll(-3, "units"))
            c.bind("<Button-5>", lambda e: c.yview_scroll(3, "units"))
        if system == "aqua":
            c.bind("<MouseWheel>", lambda e: c.yview_scroll(-e.delta, "units"))
        else:
            c.bind("<MouseWheel>", lambda e: c.yview_scroll(-int(e.delta / 120) * 3, "units"))
        return c

    def render(self):
        """Rebuild the PDF viewport for the current zoom and reading mode."""
        if self.doc is None:
            self.pdf.delete("all")
            self.pdf.create_text(
                28,
                38,
                anchor="nw",
                text="Double-click to open a PDF.",
                fill=INK,
                font=("Segoe UI", 12),
            )
            return
        self.pdf.delete("all")
        self.photos.clear()
        self.hovered = None
        self.offsets = []
        total = width = 0
        self.visible_pages = range(len(self.doc)) if self.continuous.get() else [self.page]
        for number in self.visible_pages:
            self.offsets.append(total)
            size = self.doc[number].rect
            total += round(size.height * self.zoom) + 12
            width = max(width, round(size.width * self.zoom))
        self.content_height = total - 12
        self.content_width = width
        self.update_scroll_bounds()
        self.pdf.yview_moveto(self.offsets[self.page if self.continuous.get() else 0] / self.total)
        self.refresh_pages()
        self.pdf.bind("<Leave>", lambda e: self.highlight(None))

    def update_scroll_bounds(self):
        """Allow the last continuous page to reach the top of the viewport."""
        if self.doc is None:
            return
        self.total = self.content_height
        if self.continuous.get():
            # Even a short final page must be able to reach the top of the viewport.
            self.total = max(self.total, self.offsets[-1] + self.pdf.winfo_height())
        self.pdf.configure(scrollregion=(0, 0, self.content_width, self.total))

    def refresh_pages(self):
        """Cache raster images for visible pages and update the page indicator."""
        if self.doc is None:
            return
        top = self.pdf.canvasy(0)
        first = max(0, bisect_right(self.offsets, top) - 1)
        last = max(first, bisect_right(self.offsets, top + self.pdf.winfo_height()) - 1)
        self.page = self.visible_pages[first]
        needed = self.visible_pages[first : last + 1]
        for number in self.photos.keys() - set(needed):
            self.pdf.delete(f"page{number}")
            del self.photos[number]
        for number in needed:
            if number not in self.photos:
                photo = self.page_image(number)
                self.photos[number] = photo
                self.pdf.create_image(
                    0,
                    self.offsets[self.visible_pages.index(number)],
                    anchor="nw",
                    image=photo,
                    tags=f"page{number}",
                )
                self.pdf.tag_lower(f"page{number}")
        self.counter.set(f"Page {self.page + 1} of {len(self.doc)}")

    def page_image(self, number):
        """Render a temporary highlighted copy of one zero-based PDF page."""
        # Composite translucent highlights into a display copy at render time.
        with pymupdf.open() as display:
            display.insert_pdf(self.doc, from_page=number, to_page=number)
            sheet = display[0]
            for segment in self.segments[number]:
                _, i, rectangles = next(part for part in segment.parts if part[0] == number)
                shape = sheet.new_shape()
                for rect in rectangles:
                    shape.draw_rect(rect)
                color = (0.30, 0.73, 0.64) if i % 2 else (0.94, 0.72, 0.27)
                page, index, _ = segment.parts[0]
                key = (page + 1, index, segment.text)
                if key in self.used_sources or segment.text in self.used_text:
                    color = (0.30, 0.30, 0.30)
                shape.finish(color=None, fill=color, fill_opacity=0.19)
                shape.commit()
            pix = sheet.get_pixmap(matrix=pymupdf.Matrix(self.zoom, self.zoom))
        return tk.PhotoImage(data=pix.tobytes("ppm"), format="PPM")

    def update_used_segments(self, refresh=False):
        """Track original and appended sources, including nodes in folded branches."""
        sources, texts = set(), set()
        for item, _, _ in walk(self.root):
            source = item.get("source")
            if not source:
                # Exported outlines can retain sentence text without PDF coordinates.
                texts.add(item["text"])
            for ref in (source, *item.get("appended_sources", [])):
                if isinstance(ref, dict):
                    sources.add((ref.get("page"), ref.get("sentence"), ref.get("original")))
        if (sources, texts) == (self.used_sources, self.used_text):
            return
        self.used_sources, self.used_text = sources, texts
        if refresh and self.doc is not None:
            for number in self.photos:
                photo = self.page_image(number)
                self.pdf.itemconfigure(f"page{number}", image=photo)
                self.photos[number] = photo

    def excerpt_at(self, event):
        """Find the segment beneath a pointer event in scrolled PDF coordinates."""
        if self.doc is None:
            return None
        y = self.pdf.canvasy(event.y)
        position = max(0, bisect_right(self.offsets, y) - 1)
        number = self.visible_pages[position]
        point = pymupdf.Point(
            self.pdf.canvasx(event.x) / self.zoom, (y - self.offsets[position]) / self.zoom
        )
        for segment in self.segments[number]:
            for page, _, boxes in segment.parts:
                if page == number and any(point in rect for rect in boxes):
                    return segment
        return None

    def hover(self, event):
        """Highlight the segment under the pointer."""
        self.note_scale(event)
        self.highlight(self.excerpt_at(event))

    def highlight(self, index):
        """Outline all displayed fragments of the selected PDF segment."""
        if index == self.hovered:
            return
        self.hovered = index
        self.pdf.delete("highlight")
        self.pdf.configure(cursor="hand2" if index is not None else "")
        if index is not None:
            for page, _, boxes in index.parts:
                if page in self.visible_pages:
                    offset = self.offsets[self.visible_pages.index(page)]
                    for rect in boxes:
                        self.pdf.create_rectangle(
                            rect.x0 * self.zoom,
                            rect.y0 * self.zoom + offset,
                            rect.x1 * self.zoom,
                            rect.y1 * self.zoom + offset,
                            outline=TEAL,
                            tags="highlight",
                        )

    def copy_menu(self, event):
        """Offer to copy the full segment at the pointer to the clipboard."""
        index = self.excerpt_at(event)
        if index is None:
            return
        text = index.text

        def copy():
            self.window.clipboard_clear()
            self.window.clipboard_append(text)
            self.status.set("Segment copied. Edit a node and paste to combine segments.")

        menu = tk.Menu(self.window, tearoff=False)
        menu.add_command(label="Copy segment text", command=copy)
        menu.bind("<Unmap>", lambda e: menu.after_idle(menu.destroy))
        menu.tk_popup(event.x_root, event.y_root)

    def help(self):
        """Display instructions and keyboard shortcuts for the current platform."""
        modifier = "Command" if self.window.tk.call("tk", "windowingsystem") == "aqua" else "Ctrl"
        messagebox.showinfo(
            "Editor help",
            "Drag a highlighted PDF segment to the outline. A border adds a child. A line "
            "above or below a row adds a sibling. Drop below the outline to add under the "
            "title.\n\n"
            "Drag an outline node to move its whole branch. Escape cancels a drag.\n\n"
            "Select a node and use + Child, + Sibling, Edit or Delete. Double-click a node "
            "to edit. Undo reverses the last outline change.\n\n"
            "Drop a PDF segment on Replace to change the sentence and keep its children, "
            "or on Append to extend it. You can also right-click a PDF highlight and "
            f"choose Copy segment text. Edit the destination node, paste with {modifier}+V, "
            f"then Save or press {modifier}+Enter.\n\n"
            "Enable Continuous to scroll between pages. Use Previous and Next to change "
            "pages and − or + to zoom. Click a triangle to hide or show descendants. Save "
            "summary as exports the whole hierarchy, including hidden branches.",
            parent=self.window,
        )

    def resize(self, delta):
        """Adjust zoom within the supported range and redraw the PDF."""
        self.zoom = min(2.4, max(0.6, self.zoom + delta))
        self.render()

    def turn(self, delta):
        """Navigate by a signed page offset in either reading mode."""
        if self.doc is None:
            return
        self.page = max(0, min(len(self.doc) - 1, self.page + delta))
        if self.continuous.get():
            self.pdf.yview_moveto(self.offsets[self.page] / self.total)
        else:
            self.render()

    def draw_tree(self):
        """Lay out visible nodes and record their row bounds for hit testing."""
        c = self.tree
        c.delete("all")
        self.rows = []
        if self.root is None:
            c.create_text(
                24,
                38,
                anchor="nw",
                text="Double-click to open a summary, or open a PDF to start.",
                fill=INK,
                font=("Segoe UI", 12),
            )
            return
        width = max(160, c.winfo_width() - 14)
        y = 0
        for item, parent, depth in walk(self.root, visible_only=True):
            x = min(12 + depth * 20, width - 110)
            label = c.create_text(
                x + 29,
                y + 9,
                anchor="nw",
                text=item["text"],
                width=width - x - 39,
                fill=INK,
                font=("Segoe UI", 10 if parent else 12, "normal" if parent else "bold"),
            )
            bottom = c.bbox(label)[3] + 9
            box = c.create_rectangle(
                x,
                y,
                width,
                bottom,
                outline="#c6d6cf",
                fill="#dfefe8" if item is self.selected else "white",
            )
            c.tag_lower(box, label)
            if item["children"]:
                c.create_text(
                    x + 13,
                    y + 18,
                    text="▸" if item.get("collapsed") else "▾",
                    fill=TEAL,
                    font=("Segoe UI", 12),
                )
            self.rows.append((item, parent, x, y, width, bottom))
            y = bottom + 4
        c.configure(scrollregion=(0, 0, width, max(y, c.winfo_height())))

    def expose_tree(self):
        """Redraw the outline and ask the window system to paint the canvas."""
        self.draw_tree()
        self.window.update_idletasks()
        self.tree.event_generate(
            "<Expose>",
            x=0,
            y=0,
            width=max(1, self.tree.winfo_width()),
            height=max(1, self.tree.winfo_height()),
        )

    @staticmethod
    def text_targets(left, right):
        """Return the horizontal drop intervals for replacement and append."""
        width = min(64, (right - left) // 3)
        return (("replace", right - 2 * width, right - width), ("append", right - width, right))

    def note_scale(self, event):
        """Calibrate screen-to-widget scale from a tree or PDF pointer event."""
        widget = getattr(event, "widget", None)
        if widget not in (self.tree, self.pdf):
            return
        local_x = getattr(event, "x", None)
        local_y = getattr(event, "y", None)
        if local_x is None or local_y is None:
            return
        self.factor_x = scale_factor(local_x, event.x_root - widget.winfo_rootx(), self.factor_x)
        self.factor_y = scale_factor(local_y, event.y_root - widget.winfo_rooty(), self.factor_y)

    def local_xy(self, widget, x_root, y_root):
        """Convert a screen point to widget-local coordinates."""
        return (
            screen_to_local(x_root, widget.winfo_rootx(), self.factor_x),
            screen_to_local(y_root, widget.winfo_rooty(), self.factor_y),
        )

    def target(self, event):
        """Resolve screen coordinates to an outline node, drop action, and bounds."""
        c = self.tree
        x, y = self.local_xy(c, event.x_root, event.y_root)
        if not (0 <= x < c.winfo_width() and 0 <= y < c.winfo_height()):
            return None
        y = c.canvasy(y)
        for item, parent, left, top, right, bottom in self.rows:
            if left <= x <= right and top <= y <= bottom:
                edge = min(10, (bottom - top) / 4)
                zone = "child"
                if parent and y < top + edge:
                    zone = "before"
                elif parent and y > bottom - edge:
                    zone = "after"
                elif self.drag and self.drag[1] is None:
                    for action, start, end in self.text_targets(left, right):
                        if start <= x <= end:
                            zone = action
                            break
                return item, parent, zone, (left, top, right, bottom)
        if self.drag and self.rows and y > self.rows[-1][-1]:
            return self.root, None, "child", self.rows[0][2:]

    def double_click(self, event):
        """Open an empty pane or dispatch the usual gesture on existing content."""
        self.note_scale(event)
        if event.widget is self.pdf and self.doc is None:
            self.open_pdf()
        elif event.widget is self.tree and (
            self.root is None or (not self.root["children"] and not self.target(event))
        ):
            self.open_summary()
        else:
            self.press(event, double=True)
        return "break"

    def press(self, event, double=False):
        """Select a row or start a potential PDF or outline drag."""
        self.drag = None
        self.note_scale(event)
        if event.widget is self.pdf:
            i = self.excerpt_at(event)
            if i is not None:
                self.drag = node(i.text, i.source()), None
        else:
            hit = self.target(event)
            if hit:
                self.selected, parent = hit[:2]
                in_gutter = event.x <= hit[3][0] + 25
                if double and not in_gutter:
                    self.edit()
                    return
                if in_gutter and self.selected["children"]:
                    self.selected["collapsed"] = not self.selected.get("collapsed", False)
                    self.commit()
                    return
                self.draw_tree()
                if parent:
                    self.drag = self.selected, parent
        self.start = event.x_root, event.y_root
        if self.drag:
            event.widget.grab_set()
            self.bind_drag()
            self.status.set("Drag to a row, or drop below the outline to add under the title.")
            self.motion(event)
            # Pointer polling crosses native windows on Windows. On X11 those
            # coordinates do not match widget space, so motion events are enough.
            if sys.platform == "win32":
                self.track_drag()

    def bind_drag(self):
        """Receive drag motion and release on any widget, including the preview."""
        if self.drag_bindings:
            return
        self.window.bind_all("<B1-Motion>", self.motion)
        self.window.bind_all("<ButtonRelease-1>", self.release)
        self.drag_bindings = True

    def unbind_drag(self):
        """Remove only the bindings this drag installed."""
        if not self.drag_bindings:
            return
        self.window.unbind_all("<B1-Motion>")
        self.window.unbind_all("<ButtonRelease-1>")
        self.drag_bindings = False

    def track_drag(self):
        """Keep the overlay following the pointer across native window boundaries."""
        if self.drag is None:
            return
        x, y = self.window.winfo_pointerxy()
        if (x, y) != self.drag_position:
            self.motion(SimpleNamespace(x_root=x, y_root=y))
        self.drag_poll = self.window.after(16, self.track_drag)

    def end_drag(self):
        """Release pointer capture and remove the preview and drop indicators."""
        if self.drag_poll is not None:
            self.window.after_cancel(self.drag_poll)
            self.drag_poll = None
        self.drag_position = None
        self.unbind_drag()
        if self.drag:
            owner = self.window.grab_current()
            if owner in (self.pdf, self.tree):
                owner.grab_release()
        self.drag = None
        preview = self.preview
        self.preview = None
        if preview is not None:
            preview.destroy()
        self.tree.delete("marker")

    def motion(self, event):
        """Update the destination indicator and floating preview during a drag."""
        self.note_scale(event)
        self.tree.delete("marker")
        if not self.drag:
            return
        self.drag_position = event.x_root, event.y_root
        hit = self.target(event)
        hint = "Drag to an outline row"
        if hit and any(n is hit[0] for n, _, _ in walk(self.drag[0])):
            hit = None
            hint = "Cannot move into this branch"
        if self.drag and hit:
            item, _, zone, (x, y, r, b) = hit
            _, pointer_y = self.local_xy(self.tree, event.x_root, event.y_root)
            if self.drag[1] is None and y <= self.tree.canvasy(pointer_y) <= b:
                center = (y + b) / 2
                for action, start, end in self.text_targets(x, r):
                    self.tree.create_rectangle(
                        start,
                        center - 9,
                        end,
                        center + 9,
                        fill=TEAL,
                        outline="white",
                        tags="marker",
                    )
                    self.tree.create_text(
                        (start + end) / 2, center, text=action.title(), fill="white", tags="marker"
                    )
                    if zone == action:
                        self.tree.create_rectangle(
                            start, y, end, b, outline=TEAL, width=3, tags="marker"
                        )
            if zone == "child":
                self.tree.create_rectangle(x, y, r, b, outline=TEAL, width=3, tags="marker")
            elif zone in ("before", "after"):
                pos = y if zone == "before" else b
                self.tree.create_line(x, pos, r, pos, fill=TEAL, width=4, tags="marker")
            self.status.set(
                {
                    "replace": "Replace node text",
                    "append": "Append text",
                    "child": "Add as last child",
                    "before": "Insert sibling above",
                    "after": "Insert sibling below",
                }[zone]
            )
            hint = self.status.get() + " · " + shorten(item["text"], width=44, placeholder="…")
        text = hint + "\n" + shorten(self.drag[0]["text"], width=120, placeholder="…")
        self.draw_drag_preview(event, text)

    def draw_drag_preview(self, event, text):
        """Move one borderless preview in screen coordinates across both panes."""
        # A separate compositor surface can cross the divider without moving a
        # child widget across sibling canvases or repainting their backing stores.
        creating = self.preview is None
        if creating:
            self.preview = tk.Toplevel(self.window, takefocus=False)
            self.preview.withdraw()
            self.preview.transient(self.window)
            self.preview.overrideredirect(True)
            self.preview.attributes("-topmost", True)
            self.preview_label = tk.Label(
                self.preview, bg=INK, fg="white", wraplength=310, justify="left",
                padx=9, pady=6, takefocus=False,
            )
            self.preview_label.pack(fill="both", expand=True)
            # If this window still ends up under the pointer it can take the X11 grab.
            self.preview.bind("<ButtonRelease-1>", self.release)
            self.preview_label.bind("<ButtonRelease-1>", self.release)
        self.preview_label.configure(text=text)
        width = self.preview_label.winfo_reqwidth()
        height = self.preview_label.winfo_reqheight()
        left, top = self.window.winfo_rootx(), self.window.winfo_rooty()
        x, y = preview_origin(
            event.x_root,
            event.y_root,
            width,
            height,
            left,
            top,
            left + self.window.winfo_width(),
            top + self.window.winfo_height(),
        )
        self.preview.geometry(f"{width}x{height}+{x}+{y}")
        if creating:
            self.preview.deiconify()
            self.preview.lift()

    def release(self, event):
        """Commit a valid drop after the pointer has moved beyond the click threshold."""
        if not self.drag:
            return
        drag = self.drag
        hit = self.target(event)
        self.end_drag()
        if (
            drag
            and hit
            and max(abs(event.x_root - self.start[0]), abs(event.y_root - self.start[1])) > 4
        ):
            self.insert(*drag, *hit[:3])

    def insert(self, item, old_parent, target, parent, zone):
        """Apply a drop while preserving tree order and rejecting cycles."""
        if any(n is target for n, _, _ in walk(item)):
            return
        self.snapshot()
        if zone in ("append", "replace"):
            if zone == "replace":
                target["text"] = item["text"]
                target["source"] = item["source"]
                target.pop("appended_sources", None)
            else:
                target["text"] = target["text"].rstrip() + " " + item["text"]
                target.setdefault("appended_sources", []).append(item["source"])
            self.selected = target
            self.commit()
            return
        if old_parent:
            old_parent["children"].remove(item)
        if zone == "child":
            target.pop("collapsed", None)
            target["children"].append(item)
        else:
            siblings = parent["children"]
            siblings.insert(siblings.index(target) + (zone == "after"), item)
        self.selected = item
        self.commit()

    def snapshot(self):
        """Record the current hierarchy before an undoable change."""
        self.history.append(json.dumps(self.root))
        self.history = self.history[-50:]

    def commit(self):
        """Redraw the outline and persist its working copy."""
        self.draw_tree()
        try:
            self.update_used_segments(refresh=True)
            self.savepath.parent.mkdir(parents=True, exist_ok=True)
            save_summary(self.savepath, self.root, working_copy=True)
            self.status.set("Saved to outlines/" + self.savepath.name)
        except OSError as exc:
            messagebox.showerror("Outline could not be saved", str(exc), parent=self.window)

    def parent(self):
        """Find the parent of the currently selected node."""
        return next(p for n, p, _ in walk(self.root) if n is self.selected)

    def manual(self, zone):
        """Prompt for a sentence and insert it relative to the selection."""
        if self.root is None:
            return
        parent = self.parent()
        if zone != "child" and parent is None:
            self.status.set("The title is the root. Add a child to begin.")
            return
        text = sentence_dialog(self.window, "Add child" if zone == "child" else "Add sibling")
        if text and text.strip():
            self.insert(node(text.strip()), None, self.selected, parent, zone)

    def edit(self):
        """Open the sentence editor for the selected node."""
        if self.root is None:
            return
        self.end_drag()
        text = sentence_dialog(self.window, "Edit node", self.selected["text"])
        if text and text.strip():
            self.snapshot()
            self.selected["text"] = text.strip()
            self.commit()

    def delete(self):
        """Remove the selected branch and select its parent."""
        if self.root is None:
            return
        parent = self.parent()
        if parent:
            self.snapshot()
            parent["children"].remove(self.selected)
            self.selected = parent
            self.commit()

    def undo(self):
        """Restore the most recent pre-edit hierarchy and autosave it."""
        if self.history:
            self.root = json.loads(self.history.pop())
            self.selected = self.root
            self.commit()


if __name__ == "__main__":
    window = tk.Tk()
    Editor(window, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    window.mainloop()
