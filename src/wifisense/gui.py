import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from serial.tools import list_ports

from wifisense.camera import camera_source, open_capture
from wifisense.display import View
from wifisense.pipeline import FrameTiming, run_camera
from wifisense.pose import DEFAULT_MODEL, ROLES, train_pose
from wifisense.train import CsiPrediction, train_csi_model
from wifisense.widgets import (
    VIEWS_PT,
    WallPicker,
    preview_image,
    setup_style,
    show_summary,
)


class SensingApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("WiFi Sensing — captura e treino local")
        self.root.geometry("1190x760")
        self.root.minsize(910, 620)

        self.camera_url = tk.StringVar(value="0")
        self.reference = tk.StringVar()
        self.reference_offset = tk.StringVar()
        self.tolerance = tk.StringVar(value="100")
        self._summary_path = None
        self.no_video = tk.BooleanVar()
        self.box = tk.StringVar(value="0.15,0.15,0.85,0.9")
        self.mirror = tk.BooleanVar()
        self.low_latency = tk.BooleanVar()
        self.pose_only = tk.BooleanVar()
        self.occlusion = tk.BooleanVar()
        self.rhythm = tk.BooleanVar()
        self.csi_csv = tk.StringVar()
        self.video_start = tk.StringVar()
        self.view_name = tk.StringVar(value="Câmera")
        self.angle = tk.DoubleVar(value=25)
        self._view = View("camera")
        self._wall_thread = None
        self._timing: FrameTiming | None = None
        self.pose_mode = tk.StringVar(value="Normal")
        self.serial_port = tk.StringVar()
        self.baudrate = tk.StringVar(value="921600")
        self.session_label = tk.StringVar(value="ambiente-1")
        self.status = tk.StringVar(
            value="Pronto. Use índice USB, URL de câmera IP ou arquivo. Porta serial opcional."
        )
        self.capture_stats = tk.StringVar(value="Quadros: 0 | CSI: 0")
        self.prediction_stats = tk.StringVar(
            value="Previsão Wi-Fi: modelo ainda não treinado."
        )
        self.training_status = tk.StringVar(value="Modelo CSI ainda não treinado.")

        self._frames: queue.Queue = queue.Queue(maxsize=1)
        self._events: queue.Queue = queue.Queue()
        self._stop_event: threading.Event | None = None
        self._capture_thread: threading.Thread | None = None
        self._train_thread: threading.Thread | None = None
        self._photo: tk.PhotoImage | None = None
        self._close_pending = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(16, self._poll_queues)

    def _build_ui(self):
        setup_style(self.root)
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(1, weight=1)
        header = ttk.Frame(container)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        ttk.Label(header, text="WiFi Sensing", style="Heading.TLabel").pack(
            side=tk.LEFT
        )
        ttk.Label(header, text="  /   Captura local", style="Note.TLabel").pack(
            side=tk.LEFT
        )
        self.stop_button = ttk.Button(
            header, text="Parar", command=self._stop_capture, state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.RIGHT)
        self.start_button = ttk.Button(
            header,
            text="Iniciar captura",
            command=self._start_capture,
            style="Start.TButton",
        )
        self.start_button.pack(side=tk.RIGHT, padx=8)

        self.summary_button = ttk.Button(
            header,
            text="Resumo da sessão",
            command=self._show_summary,
            state=tk.DISABLED,
        )
        self.summary_button.pack(side=tk.RIGHT, padx=8)

        tabs = ttk.Notebook(container, width=337)
        tabs.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        sources, signal, wall, training = [
            ttk.Frame(tabs, padding=(4, 10)) for _ in range(4)
        ]
        for page, title in zip(
            (sources, signal, wall, training), ("Fontes", "CSI", "Projeção", "Treino")
        ):
            tabs.add(page, text=title)

        def field(page, title, variable, values=None, button=None, state="normal"):
            ttk.Label(page, text=title, style="Note.TLabel").pack(
                anchor="w", pady=(9, 4)
            )
            row = ttk.Frame(page)
            row.pack(fill=tk.X)
            if button:
                ttk.Button(row, text=button[0], command=button[1]).pack(
                    side=tk.RIGHT, padx=(6, 0)
                )
            if values is None:
                box = ttk.Entry(row, textvariable=variable, width=12)
            else:
                box = ttk.Combobox(
                    row, textvariable=variable, values=values, width=12, state=state
                )
            box.pack(side=tk.LEFT, expand=True, fill=tk.X)
            return box

        def note(page, text):
            ttk.Label(page, text=text, wraplength=298, style="Note.TLabel").pack(
                anchor="w", pady=(12, 6)
            )

        def option(page, title, var):
            ttk.Checkbutton(page, text=title, variable=var).pack(
                anchor="w", pady=(9, 0)
            )

        for title, variable in (
            ("Câmera principal", self.camera_url),
            ("Câmera 2  ·  opcional", self.reference),
        ):
            field(
                sources,
                title,
                variable,
                ("", "0", "1", "2", "3"),
                ("Vídeo...", lambda v=variable: self._choose_video(v)),
            )
        note(
            sources,
            "Use um índice USB, /dev/video, endereço HTTP(S) ou RTSP(S), ou vídeos locais.",
        )
        field(sources, "Nome da sessão", self.session_label)
        option(sources, "Salvar dados sem gravar vídeo", self.no_video)
        option(sources, "Baixa latência ao vivo", self.low_latency)
        option(sources, "Só pose, sem segmentação", self.pose_only)
        note(
            sources,
            "Só pose reduz o processamento. Para projetar nesse modo, marque a parede na aba Projeção.",
        )

        self.port_box = field(
            signal,
            "Porta serial do ESP32",
            self.serial_port,
            ("", *self._available_ports()),
            ("Atualizar", self._refresh_ports),
        )
        field(
            signal,
            "Velocidade da serial",
            self.baudrate,
            ("115200", "230400", "460800", "921600"),
            state="readonly",
        )
        field(
            signal,
            "CSV de replay  ·  apenas com vídeo",
            self.csi_csv,
            button=("Abrir...", self._choose_csv),
        )
        field(signal, "Início do vídeo em ns  ·  opcional", self.video_start)
        field(signal, "Tolerância de câmera e CSI em ms", self.tolerance)
        option(signal, "Analisar oscilações do CSI", self.rhythm)
        note(
            signal,
            "Use serial ao vivo ou CSV com vídeo. Para iniciar o replay no primeiro pacote, deixe o tempo em branco. A frequência se refere ao sinal.",
        )

        field(wall, "Parede  ·  auto, retângulo ou quatro cantos", self.box)
        self.pick_button = ttk.Button(
            wall, text="Marcar parede na imagem", command=self._pick_wall
        )
        self.pick_button.pack(fill=tk.X, pady=(8, 0))
        field(wall, "Início do vídeo 2 em ms  ·  relativo ao 1", self.reference_offset)
        option(wall, "Espelhar projeção", self.mirror)
        option(wall, "Projetar só sem detecção na principal", self.occlusion)
        field(
            wall,
            "Modo da sessão",
            self.pose_mode,
            ("Normal", "Projetar via CSI", *ROLES),
            state="readonly",
        )
        note(
            wall,
            "Para projetar a câmera 2, use Normal. A estimativa via CSI exige um modelo aprovado, área marcada ou automática e câmera 2 vazia.",
        )
        note(
            wall,
            "Se o vídeo 2 começou depois, informe um valor positivo. Ao vivo, deixe o início em branco.",
        )

        note(
            training,
            "O treino local usa as sessões em runs/. Selecione os tipos de coleta na aba Projeção antes de gravar.",
        )
        self.train_button = ttk.Button(
            training, text="Treinar cena", command=self._start_training
        )
        self.train_button.pack(fill=tk.X, pady=8)
        self.pose_button = ttk.Button(
            training, text="Treinar pose", command=lambda: self._start_training(True)
        )
        self.pose_button.pack(fill=tk.X)
        ttk.Label(
            training,
            textvariable=self.training_status,
            wraplength=295,
            style="Accent.TLabel",
        ).pack(anchor="w", pady=16)

        monitor = ttk.Frame(container)
        monitor.grid(row=1, column=1, sticky="nsew")
        monitor.columnconfigure(0, weight=1)
        monitor.rowconfigure(1, weight=1)
        controls = ttk.Frame(monitor)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Combobox(
            controls,
            values=tuple(VIEWS_PT),
            textvariable=self.view_name,
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT)
        ttk.Label(controls, text="Giro da sala", style="Note.TLabel").pack(
            side=tk.LEFT, padx=(16, 6)
        )
        ttk.Scale(controls, from_=-180, to=180, variable=self.angle, length=145).pack(
            side=tk.LEFT
        )
        self.degrees = ttk.Label(controls, text="25°", width=6, style="Accent.TLabel")
        self.degrees.pack(side=tk.LEFT, padx=6)
        for var in (self.view_name, self.angle):
            var.trace_add("write", self._change_view)
        self.stage = tk.Frame(monitor, bg="#070e14")
        self.stage.grid(row=1, column=0, sticky="nsew")
        self.preview = tk.Label(
            self.stage,
            background="#070e14",
            foreground="#aabfcc",
            text="Aguardando captura\n\nSelecione as fontes e clique em Iniciar captura.",
        )
        self.preview.place(relwidth=1, relheight=1)
        for i, (var, style) in enumerate(
            (
                (self.capture_stats, "Accent.TLabel"),
                (self.prediction_stats, "Note.TLabel"),
            ),
            3,
        ):
            ttk.Label(monitor, textvariable=var, style=style, wraplength=520).grid(
                row=i, column=0, sticky="w", pady=(8, 0)
            )
        ttk.Label(
            monitor,
            text="Verde   câmera 1      ·      Ciano   câmera 2      ·      Laranja   CSI experimental",
            style="Note.TLabel",
            wraplength=520,
        ).grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Label(container, textvariable=self.status, wraplength=880).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(14, 0)
        )

    def _change_view(self, *args):
        # Publish an immutable snapshot. Worker threads never read Tcl variables.
        self._view = View(VIEWS_PT[self.view_name.get()], round(self.angle.get()))
        self.degrees.configure(text=f"{self._view.angle}°")

    def _choose_csv(self):
        path = filedialog.askopenfilename(
            title="Selecionar CSI", filetypes=[("CSI", "*.csv"), ("Todos", "*")]
        )
        if path:
            self.csi_csv.set(path)
            self.serial_port.set("")

    def _busy(self, busy):
        state = tk.DISABLED if busy else tk.NORMAL
        for button in (
            self.pick_button,
            self.train_button,
            self.pose_button,
            self.start_button,
        ):
            button.configure(state=state)

    def _pick_wall(self):
        self._busy(True)
        source = self.camera_url.get()
        self.status.set("Abrindo um quadro da câmera principal...")

        def read():
            try:
                camera = open_capture(camera_source(source))
                try:
                    ok, frame = camera.read()
                    if not ok or frame is None:
                        raise ValueError(
                            "A câmera não forneceu imagem para calibração."
                        )
                finally:
                    camera.release()
                self._events.put(("wall", frame))
            except Exception as exc:  # noqa: BLE001 - forward to Tk
                self._events.put(("wall_error", str(exc)))

        self._wall_thread = threading.Thread(
            target=read, name="wall-calibration", daemon=True
        )
        self._wall_thread.start()

    @staticmethod
    def _available_ports() -> list[str]:
        return sorted(port.device for port in list_ports.comports())

    def _choose_video(self, variable):
        path = filedialog.askopenfilename(title="Selecionar vídeo")
        if path:
            variable.set(path)

    def _refresh_ports(self) -> None:
        ports = self._available_ports()
        self.port_box.configure(values=("", *ports))
        if ports and not self.csi_csv.get() and self.serial_port.get() not in ports:
            self.serial_port.set(ports[0])

    def _start_capture(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        camera_url = self.camera_url.get().strip()
        session_label = self.session_label.get().strip()
        reference = self.reference.get().strip() or None
        mode = self.pose_mode.get()
        self._timing = None
        try:
            tolerance = float(self.tolerance.get().strip().replace(",", "."))
            offset = float(self.reference_offset.get().strip().replace(",", ".") or 0)
            origin = (
                int(self.video_start.get()) if self.video_start.get().strip() else None
            )
        except ValueError:
            messagebox.showerror(
                "Tempo inválido",
                "Confira a tolerância e o início do vídeo 2 em ms e o tempo do CSV em ns.",
            )
            return
        settings = {
            "get_view": lambda: self._view,
            "pose_only": self.pose_only.get(),
            "on_occlusion": self.occlusion.get(),
            "rhythm": self.rhythm.get(),
            "csi_csv": self.csi_csv.get().strip() or None,
            "video_start_ns": origin,
            "reference_camera": reference,
            "reference_offset_ms": offset,
            "sync_tolerance_ms": tolerance,
            "save_video": not self.no_video.get(),
            "baudrate": int(self.baudrate.get()),
            "projection_box": (self.box.get().strip() or None)
            if reference or mode == "Projetar via CSI"
            else None,
            "mirror": self.mirror.get(),
            "low_latency": self.low_latency.get(),
            "on_timing": self._on_timing,
            "on_stall": lambda: self._enqueue_frame(None),
            "pose_session": mode if mode in ROLES else "",
            "pose_model": DEFAULT_MODEL if mode == "Projetar via CSI" else None,
        }
        if not session_label:
            messagebox.showerror("Sessão inválida", "Informe um nome para esta sessão.")
            return

        self._stop_event = threading.Event()
        serial_port = self.serial_port.get().strip() or None
        self._busy(True)
        self.summary_button.configure(state=tk.DISABLED)
        self._using_reference = reference is not None
        self._using_signal = bool(serial_port or settings["csi_csv"])
        self._capture_thread = threading.Thread(
            target=self._capture_worker,
            args=(camera_url, serial_port, session_label, self._stop_event, settings),
            name="wifi-sensing-capture",
            daemon=True,
        )
        self.stop_button.configure(state=tk.NORMAL)
        self.status.set("Carregando modelo visual e conectando aos sensores...")
        self.capture_stats.set("Quadros: 0 | CSI: 0")
        self.prediction_stats.set("")
        self.preview.configure(image="", text="Aguardando o primeiro quadro...")
        self._capture_thread.start()

    def _capture_worker(
        self,
        camera_url: str,
        serial_port: str | None,
        session_label: str,
        stop_event: threading.Event,
        settings: dict,
    ) -> None:
        try:
            output_dir = run_camera(
                camera_url=camera_url,
                serial_port=serial_port,
                session_label=session_label,
                show_window=False,
                stop_event=stop_event,
                on_frame=self._on_frame,
                **settings,
            )
            self._events.put(("capture_done", str(output_dir.resolve())))
        except Exception as error:  # noqa: BLE001 - forward worker errors to the UI
            self._events.put(("capture_error", str(error)))

    def _on_timing(self, timing: FrameTiming):
        self._timing = timing

    def _on_frame(
        self,
        frame,
        frame_index: int,
        csi_count: int,
        csi_delta_ms: float | None,
        prediction: CsiPrediction | None,
    ) -> None:
        item = (
            frame,
            frame_index + 1,
            csi_count,
            csi_delta_ms,
            prediction,
            self._timing,
        )
        self._enqueue_frame(item)

    def _enqueue_frame(self, item):
        try:
            self._frames.put_nowait(item)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            self._frames.put_nowait(item)

    def _stop_capture(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
            self.stop_button.configure(state=tk.DISABLED)
            self.status.set("Parando captura e finalizando arquivos...")

    def _show_frame(self, item) -> None:
        frame, frame_count, csi_count, csi_delta_ms, prediction, timing = item
        self._photo = preview_image(
            frame, self.stage.winfo_width(), self.stage.winfo_height()
        )
        self.preview.configure(image=self._photo, text="")
        stats = f"Quadros: {frame_count} | CSI: {csi_count}"
        if timing:
            if timing.latency_ms is None:
                stats += f" | Análise: {timing.processing_ms:.0f} ms"
            else:
                stats += f" | Latência: {timing.latency_ms:.0f} ms | Pulados: {timing.skipped_frames}"
            if self._using_reference:
                delta = timing.reference_delta_ms
                stats += (
                    " | Cam 2 sem par" if delta is None else f" | Cam 2 {delta:+.1f} ms"
                )
            if timing.reconnections:
                stats += f" | Reconexões: {timing.reconnections}"
        self.capture_stats.set(stats)
        if self.status.get() == "Carregando modelo visual e conectando aos sensores...":
            self.status.set(
                "Captura em andamento. Use Parar para finalizar os arquivos."
            )
        if not self._using_signal:
            self.prediction_stats.set(
                "Somente vídeo. Para combinar Wi-Fi, escolha serial ou CSV na aba CSI."
            )
        elif prediction is None:
            if csi_delta_ms is None:
                status = "CSI sem amostra sincronizada dentro da tolerância."
            else:
                status = (
                    f"CSI sincronizado | Δt {csi_delta_ms:.1f} ms. "
                    "Treine o modelo para habilitar a previsão Wi-Fi."
                )
            self.prediction_stats.set(status)
        else:
            self.prediction_stats.set(
                f"CSI Δt {csi_delta_ms:.1f} ms → objeto: {prediction.object_label} "
                f"({prediction.object_confidence:.0%}); "
                f"parede visível: {'sim' if prediction.wall_visible else 'não'} "
                f"({prediction.wall_confidence:.0%})."
            )

    def _start_training(self, pose=False) -> None:
        if self._train_thread is not None and self._train_thread.is_alive():
            return
        if self._capture_thread is not None and self._capture_thread.is_alive():
            messagebox.showwarning(
                "Captura em andamento",
                "Pare a captura antes de iniciar o treino.",
            )
            return
        self._busy(True)
        self.training_status.set("Lendo sessões e treinando em CPU/GPU local...")
        self._train_thread = threading.Thread(
            target=self._training_worker,
            args=(pose,),
            name="wifi-sensing-training",
            daemon=True,
        )
        self._train_thread.start()

    def _training_worker(self, pose) -> None:
        try:
            if pose:
                self._events.put(("pose_done", str(train_pose())))
                return
            report = train_csi_model(Path("runs"))
            self._events.put(("training_done", report))
        except Exception as error:  # noqa: BLE001 - forward worker errors to the UI
            self._events.put(("training_error", str(error)))

    def _poll_queues(self) -> None:
        try:
            item = self._frames.get_nowait()
            if item is None:
                self.preview.configure(
                    image="", text="Aguardando sinal da câmera principal…"
                )
                self._photo = None
                self.prediction_stats.set("Sem quadro disponível para sincronizar.")
            else:
                self._show_frame(item)
        except queue.Empty:
            pass

        try:
            while True:
                event, payload = self._events.get_nowait()
                self._busy(False)
                if event in ("wall", "wall_error"):
                    self._wall_thread = None
                    if not self._close_pending:
                        if event == "wall":
                            self.status.set(
                                "Ajuste os quatro cantos e inicie a captura."
                            )
                            WallPicker(self.root, payload, self.box)
                        else:
                            self.status.set(payload)
                elif event == "capture_done":
                    self._summary_path = Path(payload) / "session.json"
                    self.summary_button.configure(state=tk.NORMAL)
                    self._capture_finished(f"Captura salva em {payload}")
                elif event == "capture_error":
                    self._capture_finished(f"Captura falhou: {payload}")
                    messagebox.showerror("Falha na captura", payload)
                elif event == "pose_done":
                    self.training_status.set(payload)
                elif event == "training_done":
                    report = payload
                    self.training_status.set(
                        f"Salvo em {report.model_path}; treino={report.train_samples}, "
                        f"validação={report.validation_samples}, "
                        f"objeto={report.object_accuracy:.1%} "
                        f"(balanceada={report.object_balanced_accuracy:.1%}), "
                        f"parede={report.wall_accuracy:.1%} "
                        f"(balanceada={report.wall_balanced_accuracy:.1%})."
                    )
                elif event == "training_error":
                    self.training_status.set(f"Treino não concluído: {payload}")
                    messagebox.showwarning("Dados insuficientes", payload)
        except queue.Empty:
            pass

        if (
            self._close_pending
            and self._wall_thread is None
            and not (
                self._capture_thread is not None and self._capture_thread.is_alive()
            )
            and not (self._train_thread is not None and self._train_thread.is_alive())
        ):
            self.root.destroy()
            return
        self.root.after(16, self._poll_queues)

    def _show_summary(self):
        try:
            data = json.loads(self._summary_path.read_text(encoding="utf-8"))
            show_summary(self.root, data)
        except (ValueError, KeyError, TypeError, OSError):
            messagebox.showerror(
                "Resumo indisponível",
                "Confira o arquivo session.json da última captura.",
            )

    def _capture_finished(self, message: str) -> None:
        self.status.set(message)
        self.stop_button.configure(state=tk.DISABLED)

    def _close(self) -> None:
        if self._wall_thread is not None:
            self._close_pending = True
            return
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._close_pending = True
            self._stop_capture()
            return
        if self._train_thread is not None and self._train_thread.is_alive():
            self._close_pending = True
            self.status.set("Aguardando o treino local terminar...")
            return
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SensingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
