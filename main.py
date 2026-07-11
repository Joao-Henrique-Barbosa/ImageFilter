"""Pequena interface de terminal para rodar o projeto de filtragem de imagens."""

from __future__ import annotations

import argparse
from pathlib import Path

from image_filtering import run_work


def build_parser() -> argparse.ArgumentParser:
    """Monta os argumentos pensando em uso direto pelo terminal."""

    parser = argparse.ArgumentParser(
        description=(
            "Aplica filtros espaciais e filtros no domínio da DFT a uma imagem "
            "em tons de cinza."
        )
    )
    parser.add_argument(
        "--input",
        help="Imagem de entrada. Se omitida, o projeto gera uma imagem de teste.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Pasta onde serão salvas as imagens, o relatório auxiliar e o PDF.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Tamanho da imagem de teste gerada quando --input não é usado.",
    )
    return parser


def main() -> None:
    """Executa o fluxo completo e mostra onde o PDF ficou salvo."""

    args = build_parser().parse_args()
    report = run_work(output_root=args.output_dir, input_path=args.input, size=args.size)
    print(f"Processamento concluído. Relatório: {Path(report).resolve()}")


if __name__ == "__main__":
    main()
