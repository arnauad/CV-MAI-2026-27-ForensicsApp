"""The application's main window and event coordination."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import UnidentifiedImageError

from forensics_app.core import ImageDocument
from forensics_app.tools.base import ForensicsTool
from forensics_app.tools.registry import ToolRegistry
from .image_view import ImageView
from .theme import BACKGROUND, apply_theme


OPEN_TYPES = [
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]
SAVE_TYPES = [("PNG image", "*.png"), ("JPEG image", "*.jpg"), ("TIFF image", "*.tiff")]
LAB_COLUMNS = 3  # lab buttons per row in the sidebar


class MainWindow:
    def __init__(self, root: tk.Tk, registry: ToolRegistry) -> None:
        self.root = root
        self.registry = registry
        self.document = ImageDocument()
        self.status = tk.StringVar(value="Ready. Open an image to begin.")

        self._configure_window()
        self._build_menu()
        self._build_layout()
        self._bind_shortcuts()
        self._refresh()

    def _configure_window(self) -> None:
        self.root.title("ForensicsApp")
        self.root.geometry("1180x720")
        self.root.minsize(820, 520)
        apply_theme(self.root)

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open image…", command=self.open_image, accelerator="Ctrl+O")
        file_menu.add_command(label="Save result as…", command=self.save_image, accelerator="Ctrl+Shift+S")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.destroy)
        menu.add_cascade(label="File", menu=file_menu)

        edit_menu = tk.Menu(menu, tearoff=False)
        edit_menu.add_command(label="Undo", command=self.undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="Redo", command=self.redo, accelerator="Ctrl+Y")
        edit_menu.add_command(label="Reset to original", command=self.reset)
        menu.add_cascade(label="Edit", menu=edit_menu)

        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="About", command=self.show_about)
        menu.add_cascade(label="Help", menu=help_menu)
        self.root.configure(menu=menu)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root)
        container.pack(fill="both", expand=True)

        self._build_toolbar(container)
        ttk.Frame(container, style="Line.TFrame", height=1).pack(fill="x")
        # Packed before the body so that it stays visible when the window is small
        ttk.Label(container, textvariable=self.status, anchor="w", style="Status.TLabel").pack(side="bottom", fill="x")
        ttk.Frame(container, style="Line.TFrame", height=1).pack(side="bottom", fill="x")

        body = ttk.Panedwindow(container, orient="horizontal")
        body.pack(fill="both", expand=True)
        body.add(self._build_sidebar(body), weight=0)
        self.image_view = ImageView(body)
        body.add(self.image_view, weight=1)
        body.add(self._build_inspector(body), weight=0)

    def _build_toolbar(self, parent: ttk.Frame) -> None:
        toolbar = ttk.Frame(parent, padding=(12, 8))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open image", style="Accent.TButton", command=self.open_image).pack(side="left")
        ttk.Button(toolbar, text="Save result", command=self.save_image).pack(side="left", padx=(6, 0))
        ttk.Frame(toolbar, style="Line.TFrame", width=1).pack(side="left", fill="y", padx=12)
        self.undo_button = ttk.Button(toolbar, text="Undo", command=self.undo)
        self.undo_button.pack(side="left")
        self.redo_button = ttk.Button(toolbar, text="Redo", command=self.redo)
        self.redo_button.pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Reset", command=self.reset).pack(side="left", padx=(6, 0))

    def _build_sidebar(self, parent: ttk.Panedwindow) -> ttk.Frame:
        sidebar = ttk.Frame(parent, padding=12, width=250)
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="Forensics tools", style="Title.TLabel").pack(anchor="w", pady=(0, 10))

        lab_buttons = ttk.Frame(sidebar)
        lab_buttons.pack(fill="x")
        lab_buttons.columnconfigure(tuple(range(LAB_COLUMNS)), weight=1, uniform="lab")
        self.lab_title = ttk.Label(sidebar, style="Section.TLabel")
        self.lab_title.pack(anchor="w", pady=(16, 6))
        self.lab_tools = ttk.Frame(sidebar)
        self.lab_tools.pack(fill="x")
        self._lab_buttons: dict[str, ttk.Button] = {}
        self._lab_frames: dict[str, ttk.Frame] = {}

        for index, (category, tools) in enumerate(self.registry.categories()):
            lab_button = ttk.Button(
                lab_buttons, text=category, command=lambda selected=category: self._show_lab(selected)
            )
            lab_button.grid(row=index // LAB_COLUMNS, column=index % LAB_COLUMNS, sticky="ew", padx=1, pady=1)
            self._lab_buttons[category] = lab_button

            frame = ttk.Frame(self.lab_tools)
            for tool in tools:
                button = ttk.Button(
                    frame,
                    text=tool.title,
                    style="Tool.TButton",
                    command=lambda selected=tool: self.run_tool(selected),
                )
                button.pack(fill="x", pady=2)
                button.bind("<Enter>", lambda _event, selected=tool: self.status.set(selected.description))
                button.bind("<Leave>", lambda _event: self.status.set("Ready."))
            self._lab_frames[category] = frame

        self._show_lab(self.registry.categories()[0][0])
        return sidebar

    def _build_inspector(self, parent: ttk.Panedwindow) -> ttk.Frame:
        inspector = ttk.Frame(parent, padding=12, width=280)
        inspector.pack_propagate(False)
        ttk.Label(inspector, text="Results", style="Title.TLabel").pack(anchor="w", pady=(0, 10))
        self.results = ttk.Treeview(
            inspector, columns=("value",), show="tree headings", height=15, style="Results.Treeview"
        )
        self.results.heading("#0", text="Property", anchor="w")
        self.results.heading("value", text="Value", anchor="w")
        self.results.column("#0", width=115, stretch=True)
        self.results.column("value", width=135, stretch=True)
        self.results.tag_configure("alternate", background=BACKGROUND)
        self.results.pack(fill="both", expand=True)
        return inspector

    def _show_lab(self, category: str) -> None:
        self.lab_title.configure(text=f"{category} tools")
        for name, frame in self._lab_frames.items():
            selected = name == category
            self._lab_buttons[name].configure(style="SelectedLab.TButton" if selected else "Lab.TButton")
            frame.pack(fill="x") if selected else frame.pack_forget()

    def _bind_shortcuts(self) -> None:
        self.root.bind_all("<Control-o>", lambda _event: self.open_image())
        self.root.bind_all("<Control-Shift-S>", lambda _event: self.save_image())
        self.root.bind_all("<Control-z>", lambda _event: self.undo())
        self.root.bind_all("<Control-y>", lambda _event: self.redo())

    def open_image(self) -> None:
        filename = filedialog.askopenfilename(title="Open evidence image", filetypes=OPEN_TYPES)
        if not filename:
            return
        try:
            self.document.load(filename)
        except (OSError, UnidentifiedImageError) as error:
            messagebox.showerror("Could not open image", str(error), parent=self.root)
            return
        self.status.set(f"Opened {Path(filename).name}")
        self._show_default_details()
        self._refresh()

    def save_image(self) -> None:
        if not self._require_image():
            return
        source = self.document.path
        initial = f"{source.stem}_result.png" if source else "result.png"
        filename = filedialog.asksaveasfilename(
            title="Save processed image",
            defaultextension=".png",
            initialfile=initial,
            filetypes=SAVE_TYPES,
        )
        if not filename:
            return
        try:
            self.document.save(filename)
        except OSError as error:
            messagebox.showerror("Could not save image", str(error), parent=self.root)
            return
        self.status.set(f"Saved result as {Path(filename).name}")

    def run_tool(self, tool: ForensicsTool) -> None:
        if tool.requires_image and not self._require_image():
            return
        try:
            result = tool.run(self.root, self.document)
        except Exception as error:  # keep one student feature from crashing the shell
            messagebox.showerror(f"{tool.title} failed", str(error), parent=self.root)
            self.status.set(f"Error in {tool.title}.")
            return
        if result is None:
            self.status.set(f"Cancelled {tool.title}.")
            return
        if result.image is not None and self.document.is_loaded:
            self.document.apply(result.image)
        elif result.image is not None:  # tools that do not need an input image
            self.document.original = result.image.copy()
            self.document.current = result.image.copy()
        self._show_details(result.details)
        self.status.set(result.message)
        self._refresh()

    def undo(self) -> None:
        if self.document.undo():
            self.status.set("Undid the last image operation.")
            self._show_default_details()
            self._refresh()

    def redo(self) -> None:
        if self.document.redo():
            self.status.set("Redid the image operation.")
            self._show_default_details()
            self._refresh()

    def reset(self) -> None:
        if self.document.reset():
            self.status.set("Restored the original image.")
            self._show_default_details()
            self._refresh()

    def _require_image(self) -> bool:
        if self.document.is_loaded:
            return True
        messagebox.showinfo("No image loaded", "Open an image first.", parent=self.root)
        return False

    def _refresh(self) -> None:
        self.image_view.show(self.document.current)
        self.undo_button.configure(state="normal" if self.document.can_undo else "disabled")
        self.redo_button.configure(state="normal" if self.document.can_redo else "disabled")
        title = self.document.path.name if self.document.path else "No image"
        self.root.title(f"ForensicsApp — {title}")

    def _show_default_details(self) -> None:
        image = self.document.current
        if image is None:
            self._show_details({})
            return
        self._show_details(
            {
                "File": self.document.path.name if self.document.path else "—",
                "Size": f"{image.width} × {image.height}",
                "Mode": image.mode,
            }
        )

    def _show_details(self, details: dict[str, object]) -> None:
        for item in self.results.get_children():
            self.results.delete(item)
        for index, (name, value) in enumerate(details.items()):
            tags = ("alternate",) if index % 2 else ()
            self.results.insert("", "end", text=str(name), values=(str(value),), tags=tags)

    def show_about(self) -> None:
        messagebox.showinfo(
            "About ForensicsApp",
            "A modular image-forensics application for the Computer Vision course.\n\n"
            "Add each weekly feature as a tool in forensics_app/tools/.",
            parent=self.root,
        )
