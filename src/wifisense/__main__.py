import argparse

from wifisense.pipeline import run_camera


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segmenta paredes e marca objetos no stream local de uma câmera."
    )
    parser.add_argument(
        "--camera-url",
        required=True,
        help="URL do stream MJPEG, por exemplo http://192.168.1.20:8080/video",
    )
    parser.add_argument("--output-dir", help="Pasta de saída (padrão: runs/<data-hora>)")
    parser.add_argument(
        "--model-id",
        default=None,
        help="ID Hugging Face ou caminho local de um modelo SegFormer ADE20K.",
    )
    parser.add_argument("--output-fps", type=float, default=10)
    parser.add_argument("--serial-port", help="Porta COM conectada ao ESP32, ex.: COM4.")
    parser.add_argument("--sync-tolerance-ms", type=float, default=100)
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Grava os resultados sem abrir a janela de visualização.",
    )
    args = parser.parse_args()

    output_dir = run_camera(
        camera_url=args.camera_url,
        output_dir=args.output_dir,
        model_id=args.model_id,
        output_fps=args.output_fps,
        show_window=not args.no_display,
        serial_port=args.serial_port,
        sync_tolerance_ms=args.sync_tolerance_ms,
    )
    print(f"Resultados gravados em: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
