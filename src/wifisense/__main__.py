import argparse

from wifisense.pipeline import run_camera
from wifisense.pose import ROLES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combina câmera, esqueleto visual e CSI com projeção 2D opcional."
    )
    parser.add_argument(
        "--camera-url",
        "--camera",
        required=True,
        help="Índice de webcam, /dev/videoN, HTTP(S), RTSP(S) ou vídeo local",
    )
    parser.add_argument(
        "--output-dir", help="Pasta de saída (padrão: runs/<data-hora>)"
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="ID Hugging Face ou caminho local de um modelo SegFormer ADE20K.",
    )
    parser.add_argument("--output-fps", type=float, default=10)
    parser.add_argument(
        "--serial-port", help="Porta COM conectada ao ESP32, ex.: COM4."
    )
    parser.add_argument(
        "--baudrate", type=int, default=921600, help="Velocidade da serial do ESP32"
    )
    parser.add_argument("--sync-tolerance-ms", type=float, default=100)
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Grava os resultados sem abrir a janela de visualização.",
    )
    parser.add_argument(
        "--reference-camera", help="Segunda câmera ou vídeo com visão das pessoas"
    )
    parser.add_argument(
        "--wall-box", help="auto ou x1,y1,x2,y2 em coordenadas normalizadas"
    )
    parser.add_argument(
        "--mirror", action="store_true", help="Inverter eixo horizontal da projeção"
    )
    parser.add_argument(
        "--pose-session", choices=ROLES, help="Finalidade da captura supervisionada"
    )
    parser.add_argument(
        "--pose-model", help="Modelo local de pose CSI aprovado na validação"
    )
    parser.add_argument(
        "--low-latency",
        action="store_true",
        help="Ao vivo, segmenta em segundo plano a 224x224, até 5 vezes/s",
    )
    parser.add_argument(
        "--pose-only",
        action="store_true",
        help="Executa apenas a pose visual, sem carregar SegFormer",
    )
    parser.add_argument("--csi-csv", help="Reproduzir CSV CSI com vídeo local")
    parser.add_argument(
        "--video-start-ns",
        type=int,
        help="Timestamp do primeiro quadro no relógio do CSV, em ns",
    )
    parser.add_argument(
        "--rhythm", action="store_true", help="Analisar oscilações do sinal CSI"
    )
    args = parser.parse_args()

    try:
        output_dir = run_camera(
            camera_url=args.camera_url,
            low_latency=args.low_latency,
            pose_only=args.pose_only,
            csi_csv=args.csi_csv,
            video_start_ns=args.video_start_ns,
            rhythm=args.rhythm,
            reference_camera=args.reference_camera,
            projection_box=args.wall_box,
            pose_session=args.pose_session or "",
            pose_model=args.pose_model,
            mirror=args.mirror,
            output_dir=args.output_dir,
            model_id=args.model_id,
            output_fps=args.output_fps,
            show_window=not args.no_display,
            serial_port=args.serial_port,
            baudrate=args.baudrate,
            sync_tolerance_ms=args.sync_tolerance_ms,
        )
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    print(f"Resultados gravados em: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
