import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from serial.tools import list_ports

from wifisense.pipeline import FrameTiming, run_camera
from wifisense.pose import DEFAULT_MODEL, ROLES, train_pose
from wifisense.train import CsiPrediction, train_csi_model


class SensingApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("WiFi Sensing — captura e treino local")
        self.root.geometry("1060x830")
        self.root.minsize(800, 600)

        self.camera_url = tk.StringVar(value="0")
        self.reference = tk.StringVar()
        self.box = tk.StringVar(value="0.15,0.15,0.85,0.9")
        self.mirror = tk.BooleanVar()
        self.low_latency = tk.BooleanVar()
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

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(6, weight=1)

        for row, title, variable in (
            (0, "Câmera principal", self.camera_url),
            (1, "Câmera 2 (opcional)", self.reference),
        ):
            ttk.Label(container, text=title).grid(row=row, column=0, sticky="w")
            ttk.Combobox(
                container, textvariable=variable, values=("", "0", "1", "2", "3")
            ).grid(row=row, column=1, columnspan=2, sticky="ew", pady=3)
            ttk.Button(
                container,
                text="Vídeo…",
                command=lambda v=variable: self._choose_video(v),
            ).grid(row=row, column=3, padx=6)
        ttk.Label(container, text="ESP32 serial").grid(row=2, column=0, sticky="w")
        self.port_box = ttk.Combobox(
            container,
            textvariable=self.serial_port,
            values=self._available_ports(),
            width=14,
        )
        self.port_box.grid(row=2, column=1, sticky="w", pady=4)
        ttk.Button(
            container, text="Atualizar portas", command=self._refresh_ports
        ).grid(row=2, column=2, sticky="w", padx=8)
        ttk.Combobox(
            container,
            textvariable=self.baudrate,
            values=("115200", "230400", "460800", "921600"),
            state="readonly",
            width=10,
        ).grid(row=2, column=3, sticky="w")
        ttk.Label(container, text="Sessão").grid(row=3, column=0, sticky="w")
        ttk.Entry(container, textvariable=self.session_label, width=28).grid(
            row=3, column=1, sticky="w"
        )
        ttk.Combobox(
            container,
            textvariable=self.pose_mode,
            state="readonly",
            values=("Normal", "Projetar via CSI", *ROLES),
            width=21,
        ).grid(row=3, column=2, sticky="w", padx=8)
        ttk.Label(container, text="Parede (auto ou x1,y1,x2,y2)").grid(
            row=4, column=0, sticky="w"
        )
        ttk.Entry(container, textvariable=self.box, width=28).grid(
            row=4, column=1, sticky="w", pady=4
        )
        ttk.Checkbutton(container, text="Espelhar projeção", variable=self.mirror).grid(
            row=4, column=2, sticky="w"
        )

        ttk.Checkbutton(
            container, text="Baixa latência", variable=self.low_latency
        ).grid(row=4, column=3, sticky="w")

        controls = ttk.Frame(container)
        controls.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(8, 4))
        self.start_button = ttk.Button(
            controls,
            text="Iniciar captura",
            command=self._start_capture,
        )
        self.start_button.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_button = ttk.Button(
            controls,
            text="Parar",
            command=self._stop_capture,
            state=tk.DISABLED,
        )
        self.stop_button.pack(side=tk.LEFT)
        ttk.Label(controls, textvariable=self.capture_stats).pack(side=tk.RIGHT, padx=8)

        self.preview = ttk.Label(
            container,
            text="A prévia semântica aparecerá aqui.\n"
            "A segmentação é por câmera, não um mapa 3D/SLAM.",
            anchor=tk.CENTER,
            relief=tk.SUNKEN,
        )
        self.preview.grid(
            row=6,
            column=0,
            columnspan=4,
            sticky="nsew",
            pady=6,
        )

        ttk.Label(container, textvariable=self.status, wraplength=950).grid(
            row=7, column=0, columnspan=4, sticky="w", pady=4
        )
        ttk.Label(container, textvariable=self.prediction_stats, wraplength=950).grid(
            row=8, column=0, columnspan=4, sticky="w", pady=4
        )

        training = ttk.LabelFrame(container, text="Rede neural Wi-Fi local", padding=8)
        training.grid(row=9, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        training.columnconfigure(0, weight=1)
        ttk.Label(
            training,
            text="Verde · câmera principal     Ciano · câmera 2     Laranja · pose CSI experimental. "
            "Para treinar pose, grave as quatro modalidades com o ESP32 e visão da área de referência.",
            wraplength=490,
        ).grid(row=0, column=0, sticky="w")
        self.train_button = ttk.Button(
            training,
            text="Treinar cena",
            command=self._start_training,
        )
        self.train_button.grid(row=0, column=1, padx=(12, 0))
        self.pose_button = ttk.Button(
            training, text="Treinar pose", command=lambda: self._start_training(True)
        )
        self.pose_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(training, textvariable=self.training_status, wraplength=950).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )

    @staticmethod
    def _available_ports() -> list[str]:
        return sorted(port.device for port in list_ports.comports())

    def _choose_video(self, variable):
        path = filedialog.askopenfilename(title="Selecionar vídeo")
        if path:
            variable.set(path)

    def _refresh_ports(self) -> None:
        ports = self._available_ports()
        self.port_box.configure(values=ports)
        if ports and self.serial_port.get() not in ports:
            self.serial_port.set(ports[0])

    def _start_capture(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        camera_url = self.camera_url.get().strip()
        session_label = self.session_label.get().strip()
        reference = self.reference.get().strip() or None
        mode = self.pose_mode.get()
        settings = {
            "reference_camera": reference,
            "baudrate": int(self.baudrate.get()),
            "projection_box": (self.box.get().strip() or None)
            if reference or mode == "Projetar via CSI"
            else None,
            "mirror": self.mirror.get(),
            "low_latency": self.low_latency.get(),
            "on_timing": self._on_timing,
            "pose_session": mode if mode in ROLES else "",
            "pose_model": DEFAULT_MODEL if mode == "Projetar via CSI" else None,
        }
        if not session_label:
            messagebox.showerror("Sessão inválida", "Informe um nome para esta sessão.")
            return

        self._stop_event = threading.Event()
        serial_port = self.serial_port.get().strip() or None
        self._using_serial = bool(serial_port)
        self._capture_thread = threading.Thread(
            target=self._capture_worker,
            args=(camera_url, serial_port, session_label, self._stop_event, settings),
            name="wifi-sensing-capture",
            daemon=True,
        )
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.train_button.configure(state=tk.DISABLED)
        self.pose_button.configure(state=tk.DISABLED)
        self.status.set("Carregando modelo visual e conectando aos sensores...")
        self.capture_stats.set("Quadros: 0 | CSI: 0")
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
        height, width = frame.shape[:2]
        scale = min(960 / width, 480 / height, 1.0)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        # Tk accepts binary PPM directly. Avoid PNG compression and base64 on the UI thread.
        height, width = frame.shape[:2]
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.preview.configure(image=self._photo, text="")
        stats = f"Quadros: {frame_count} | CSI: {csi_count}"
        if timing:
            if timing.latency_ms is None:
                stats += f" | Análise: {timing.processing_ms:.0f} ms"
            else:
                stats += f" | Latência: {timing.latency_ms:.0f} ms | Pulados: {timing.skipped_frames}"
        self.capture_stats.set(stats)
        if self.status.get() == "Carregando modelo visual e conectando aos sensores...":
            self.status.set(
                "Captura em andamento. Use Parar para finalizar os arquivos."
            )
        if not self._using_serial:
            self.prediction_stats.set(
                "Somente vídeo. Para combinar Wi-Fi, selecione a porta serial do ESP32."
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
        self.start_button.configure(state=tk.DISABLED)
        self.train_button.configure(state=tk.DISABLED)
        self.pose_button.configure(state=tk.DISABLED)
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
            self._show_frame(self._frames.get_nowait())
        except queue.Empty:
            pass

        try:
            while True:
                event, payload = self._events.get_nowait()
                if event == "capture_done":
                    self._capture_finished(f"Captura salva em {payload}")
                elif event == "capture_error":
                    self._capture_finished(f"Captura falhou: {payload}")
                    messagebox.showerror("Falha na captura", payload)
                elif event == "pose_done":
                    self.training_status.set(payload)
                    self.train_button.configure(state=tk.NORMAL)
                    self.pose_button.configure(state=tk.NORMAL)
                    self.start_button.configure(state=tk.NORMAL)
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
                    self.train_button.configure(state=tk.NORMAL)
                    self.pose_button.configure(state=tk.NORMAL)
                    self.start_button.configure(state=tk.NORMAL)
                elif event == "training_error":
                    self.training_status.set(f"Treino não concluído: {payload}")
                    self.train_button.configure(state=tk.NORMAL)
                    self.pose_button.configure(state=tk.NORMAL)
                    self.start_button.configure(state=tk.NORMAL)
                    messagebox.showwarning("Dados insuficientes", payload)
        except queue.Empty:
            pass

        if (
            self._close_pending
            and not (
                self._capture_thread is not None and self._capture_thread.is_alive()
            )
            and not (self._train_thread is not None and self._train_thread.is_alive())
        ):
            self.root.destroy()
            return
        self.root.after(16, self._poll_queues)

    def _capture_finished(self, message: str) -> None:
        self.status.set(message)
        self.start_button.configure(state=tk.NORMAL)
        self.stop_button.configure(state=tk.DISABLED)
        if self._train_thread is None or not self._train_thread.is_alive():
            self.train_button.configure(state=tk.NORMAL)
            self.pose_button.configure(state=tk.NORMAL)

    def _close(self) -> None:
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
