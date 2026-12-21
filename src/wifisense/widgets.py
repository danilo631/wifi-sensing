"""Tk widgets. All Tk access stays on the event loop thread."""

import tkinter as tk
from tkinter import font, ttk

import cv2

from .fusion import wall_box

BG = "#101820"
TEXT = "#e4f1f4"
MUTED = "#9eafc0"
FIELD = "#1d2c39"
ACCENT = "#61e4bb"
VIEWS_PT = {
    "Câmera": "camera",
    "Noturna": "night",
    "Sala 3D": "room",
    "Painel": "dashboard",
    "Clássica": "classic",
}


def setup_style(root):
    root.configure(background=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        ".",
        background=BG,
        foreground=TEXT,
        bordercolor=BG,
        lightcolor=BG,
        darkcolor=BG,
        focuscolor=BG,
        fieldbackground=FIELD,
        arrowcolor=TEXT,
    )
    family = font.nametofont("TkDefaultFont").actual("family")
    style.configure("Heading.TLabel", font=(family, 17, "bold"))
    style.configure("Note.TLabel", foreground=MUTED)
    style.configure("Accent.TLabel", foreground=ACCENT)
    style.configure("TNotebook.Tab", padding=(10, 9))
    style.map(
        "TNotebook.Tab",
        background=[("selected", FIELD)],
        foreground=[("selected", ACCENT)],
    )
    style.configure("TButton", padding=(9, 7), background=FIELD)
    style.map(
        "TButton",
        background=[("active", "#324659")],
        foreground=[("disabled", "#8494a2")],
    )
    style.configure("Start.TButton", foreground=BG, background=ACCENT)
    style.map("Start.TButton", background=[("disabled", FIELD), ("active", "#93f4d8")])
    style.map(
        "TCheckbutton",
        background=[("active", BG)],
        indicatorbackground=[("selected", ACCENT), ("!selected", FIELD)],
    )
    style.configure("TScale", troughcolor=FIELD, background=ACCENT)
    for item in ("TEntry", "TCombobox"):
        style.configure(
            item,
            padding=6,
            insertcolor=TEXT,
            background=FIELD,
            selectbackground="#246757",
            selectforeground="white",
        )
        style.map(
            item, fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)]
        )
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)


def preview_image(frame, width, height):
    h, w = frame.shape[:2]
    factor = min(width / w, height / h, 1.0)
    if factor < 1:
        frame = cv2.resize(
            frame,
            (max(1, round(w * factor)), max(1, round(h * factor))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = frame.shape[:2]
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")


class WallPicker(tk.Toplevel):
    def __init__(self, root, frame, target):
        super().__init__(root, background=BG)
        self.title("Calibrar projeção")
        self.transient(root)
        self.target = target
        self.points = []
        self.photo = preview_image(
            frame,
            min(root.winfo_screenwidth() - 90, 1100),
            min(root.winfo_screenheight() - 220, 700),
        )
        self.note = tk.StringVar()
        ttk.Label(self, textvariable=self.note, style="Accent.TLabel").pack(
            padx=12, pady=12
        )
        self.canvas = tk.Canvas(
            self,
            width=self.photo.width(),
            height=self.photo.height(),
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.bind("<Button-1>", self._click)
        actions = ttk.Frame(self, padding=12)
        actions.pack(fill=tk.X)
        ttk.Button(actions, text="Desfazer", command=self._undo).pack(side=tk.LEFT)
        ttk.Button(actions, text="Cancelar", command=self.destroy).pack(
            side=tk.LEFT, padx=6
        )
        self.apply = ttk.Button(
            actions, text="Usar área", style="Start.TButton", command=self._save
        )
        self.apply.pack(side=tk.RIGHT)
        self.bind("<Escape>", lambda e: self.destroy())
        self._redraw()
        self.grab_set()

    def _click(self, event):
        if len(self.points) < 4:
            self.points.append((event.x, event.y))
            self._redraw()

    def _undo(self):
        if self.points:
            self.points.pop()
            self._redraw()

    def _redraw(self):
        self.canvas.delete("guide")
        count = len(self.points)
        self.apply.configure(state=tk.DISABLED)
        if count > 1:
            path = self.points + self.points[:1] if count == 4 else self.points
            self.canvas.create_line(*path, fill=ACCENT, width=2, tags="guide")
        for i, (x, y) in enumerate(self.points, 1):
            self.canvas.create_oval(
                x - 5, y - 5, x + 5, y + 5, fill=ACCENT, tags="guide"
            )
            self.canvas.create_text(
                x + 10, y - 10, text=str(i), fill="white", tags="guide"
            )
        if count < 4:
            corner = (
                "superior esquerdo",
                "superior direito",
                "inferior direito",
                "inferior esquerdo",
            )[count]
            self.note.set(f"{count + 1} de 4   ·   Marque o canto {corner}")
            return
        self.value = ",".join(
            f"{v / max(1, d - 1):.6f}"
            for point in self.points
            for v, d in zip(point, (self.photo.width(), self.photo.height()))
        )
        try:
            wall_box(self.value)
        except ValueError:
            self.note.set(
                "Área inválida. Desfaça e marque os cantos em sentido horário."
            )
        else:
            self.note.set("Confira a área marcada antes de aplicar.")
            self.apply.configure(state=tk.NORMAL)

    def _save(self):
        self.target.set(self.value)
        self.destroy()


def show_summary(root, data):
    """Present acquisition quality separately from the offline CSI join."""
    rows = [
        ("Quadros processados", str(data["frames"])),
        ("Intervalo entre o primeiro e o último", f"{data['elapsed_s']:.2f} s"),
        ("Quadros com pose na principal", str(data["camera_pose_frames"])),
        ("Quadros com projeção", str(data["projection_frames"])),
        ("Vídeo salvo", "Sim" if data["video_saved"] else "Não"),
    ]
    if data["frames_per_second"] is not None:
        rows.append(("Quadros por segundo", f"{data['frames_per_second']:.1f}"))
    if data["mean_latency_ms"] is not None:
        rows.extend(
            [
                ("Latência média até a prévia", f"{data['mean_latency_ms']:.1f} ms"),
                ("Quadros pulados", str(data["skipped_frames"])),
                ("Reconexões", str(data["reconnections"])),
            ]
        )
    for key, title in (("reference", "Câmera 2"), ("csi", "CSI")):
        link = data[key]
        if link is None:
            continue
        rows.append(
            (f"{title} durante a captura", f"{link['matched']} de {data['frames']}")
        )
        if link["mean_absolute_ms"] is not None:
            rows.append(
                (
                    f"{title} · diferença média absoluta",
                    f"{link['mean_absolute_ms']:.1f} ms",
                )
            )
    if data["csi"]:
        rows.append(
            (
                "CSI após a sincronização final",
                f"{data['csi']['synchronized_rows']} de {data['frames']}",
            )
        )

    window = tk.Toplevel(root, background=BG)
    window.title("Resumo da sessão")
    window.transient(root)
    content = ttk.Frame(window, padding=18)
    content.pack(fill=tk.BOTH, expand=True)
    for index, (name, value) in enumerate(rows):
        ttk.Label(content, text=name).grid(row=index, column=0, sticky="w", pady=4)
        ttk.Label(content, text=value, style="Accent.TLabel").grid(
            row=index, column=1, sticky="e", padx=(28, 0)
        )
    ttk.Button(content, text="Fechar", command=window.destroy).grid(
        row=len(rows), column=1, sticky="e", pady=(12, 0)
    )
    window.bind("<Escape>", lambda e: window.destroy())
    return window
