import argparse
from pathlib import Path

from wifisense.csi import synchronize_observations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Associa observações visuais às amostras CSI mais próximas."
    )
    parser.add_argument("--observations", required=True, help="CSV gerado pela câmera.")
    parser.add_argument("--csi-csv", required=True, help="CSV do coletor CSI.")
    parser.add_argument("--output", required=True, help="CSV sincronizado de saída.")
    parser.add_argument("--tolerance-ms", type=float, default=100)
    args = parser.parse_args()

    count = synchronize_observations(
        observations_path=args.observations,
        csi_path=args.csi_csv,
        output_path=args.output,
        tolerance_ms=args.tolerance_ms,
    )
    print(
        f"{count} observações sincronizadas; "
        f"arquivo salvo em {Path(args.output).resolve()}."
    )


if __name__ == "__main__":
    main()
