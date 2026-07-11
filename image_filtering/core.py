"""Núcleo do projeto de filtragem de imagens.

Este arquivo concentra a parte matemática e a geração dos materiais de saída.
Ele evita esconder as etapas importantes: os filtros espaciais passam pela
convolução 2D, e os filtros frequenciais passam por DFT, máscara e DFT inversa.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image


BoundaryMode = Literal["edge", "constant", "reflect", "symmetric", "wrap"]
PassType = Literal["lowpass", "highpass"]
FrequencyDirection = Literal["both", "horizontal"]

UINT8_MIN = 0.0
UINT8_MAX = 255.0


@dataclass(slots=True)
class ProcessingResult:
    """Agrupa tudo que precisamos saber sobre uma imagem processada.

    Alguns resultados vêm só de uma convolução espacial. Outros também carregam
    máscara e espectros, porque o relatório precisa mostrar o que aconteceu no
    domínio da DFT.
    """

    number: int
    slug: str
    title: str
    description: str
    pixels: np.ndarray
    display_pixels: np.ndarray
    signed_output: bool = False
    kernel: np.ndarray | None = None
    mask: np.ndarray | None = None
    original_spectrum: np.ndarray | None = None
    filtered_spectrum: np.ndarray | None = None
    output_path: Path | None = None
    mask_path: Path | None = None
    filtered_spectrum_path: Path | None = None
    panel_path: Path | None = None


def to_uint8(pixels: np.ndarray) -> np.ndarray:
    """Converte valores numéricos para uma imagem de 8 bits pronta para salvar."""

    values = np.asarray(pixels, dtype=np.float64)
    return np.rint(np.clip(values, UINT8_MIN, UINT8_MAX)).astype(np.uint8)


def display_signed_pixels(pixels: np.ndarray, zero_level: float = 128.0) -> np.ndarray:
    """Desloca uma resposta assinada para que zero apareça como cinza médio."""

    return np.asarray(pixels, dtype=np.float64) + float(zero_level)


def normalize_to_uint8(values: np.ndarray, percentile: float = 99.8) -> np.ndarray:
    """Prepara matrizes como espectros para visualização em tons de cinza.

    Espectros costumam ter poucos valores muito altos. O percentil evita que
    esses picos deixem todo o resto escuro demais.
    """

    data = np.asarray(values, dtype=np.float64)
    low = float(np.min(data))
    high = float(np.percentile(data, percentile))
    if not math.isfinite(high) or high <= low:
        high = float(np.max(data))
    if high <= low:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data - low) * (UINT8_MAX / (high - low))
    return to_uint8(scaled)


def read_grayscale_image(path: str | Path) -> np.ndarray:
    """Lê uma imagem qualquer e entrega uma matriz em tons de cinza."""

    source = Path(path)
    with Image.open(source) as image:
        grayscale = image.convert("L")
        pixels = np.asarray(grayscale, dtype=np.float64)

    if pixels.ndim != 2:
        raise ValueError("A imagem precisa ser convertível para uma matriz 2D em tons de cinza.")
    if pixels.shape[0] < 512 or pixels.shape[1] < 512:
        raise ValueError("A imagem precisa ter pelo menos 512x512 pixels.")
    return pixels


def write_grayscale_png(path: str | Path, pixels: np.ndarray) -> None:
    """Salva uma matriz como PNG monocromático de 8 bits."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(pixels)).save(destination)


def generate_standard_test_image(size: int = 512) -> np.ndarray:
    """Gera uma imagem de teste com detalhes úteis para comparar filtros.

    A imagem mistura regiões suaves, degraus, bordas, padrões finos e texturas.
    Isso torna mais fácil enxergar a diferença entre suavização e realce de
    altas frequências.
    """

    size = int(size)
    if size < 512:
        raise ValueError("A imagem de teste precisa ter pelo menos 512x512 pixels.")

    y, x = np.indices((size, size), dtype=np.float64)
    center = (size - 1.0) / 2.0
    radius = np.hypot(x - center, y - center)
    theta = np.arctan2(y - center, x - center)

    # Fundo suave: bom para ver quanto cada filtro preserva baixas frequências.
    ramp = 62.0 + 145.0 * x / max(size - 1.0, 1.0)
    horizontal_sine = 24.0 * np.sin(2.0 * math.pi * x / 32.0)
    vertical_sine = 18.0 * np.sin(2.0 * math.pi * y / 64.0)
    diagonal_sine = 12.0 * np.sin(2.0 * math.pi * (x + y) / 23.0)
    image = ramp + horizontal_sine + vertical_sine + diagonal_sine

    # Padrões alternados e barras finas reagem fortemente aos passa-altas.
    checker = ((x // 8 + y // 8) % 2) * 170.0 + 42.0
    lower_left = (y >= 0.60 * size) & (x < 0.42 * size)
    image[lower_left] = checker[lower_left]

    fine_bars = 105.0 + 105.0 * ((x // 4) % 2)
    lower_right = (y >= 0.62 * size) & (x >= 0.58 * size)
    image[lower_right] = fine_bars[lower_right]

    gray_steps = np.floor(8.0 * x / size) * (UINT8_MAX / 7.0)
    top_band = y < 0.16 * size
    image[top_band] = gray_steps[top_band]

    # O alvo radial cria bordas em várias direções, útil para filtros 2D.
    star_mask = radius < 0.23 * size
    star = 60.0 + 160.0 * (np.sin(32.0 * theta) > 0.0)
    image[star_mask] = star[star_mask]

    ring_mask = (radius > 0.30 * size) & (radius < 0.34 * size)
    image[ring_mask] = 235.0
    cross_mask = (np.abs(x - center) < 1.5) | (np.abs(y - center) < 1.5)
    image[cross_mask] = 20.0

    return to_uint8(image).astype(np.float64)


def average_kernel(size: int) -> np.ndarray:
    """Cria o filtro passa-baixas de média k por k."""

    size = int(size)
    if size < 1 or size % 2 == 0:
        raise ValueError("O tamanho do filtro de média precisa ser positivo e ímpar.")
    return np.full((size, size), 1.0 / float(size * size), dtype=np.float64)


def inverse_highpass_kernel(size: int) -> np.ndarray:
    """Cria o passa-altas complementar: impulso menos passa-baixas."""

    kernel = -average_kernel(size)
    center = size // 2
    kernel[center, center] += 1.0
    return kernel


def convolve2d_same(
    image: np.ndarray,
    kernel: np.ndarray,
    boundary: BoundaryMode = "edge",
) -> np.ndarray:
    """Aplica a soma de convolução 2D preservando o tamanho da imagem."""

    pixels = np.asarray(image, dtype=np.float64)
    coefficients = np.asarray(kernel, dtype=np.float64)
    if pixels.ndim != 2:
        raise ValueError("A imagem precisa ser uma matriz 2D.")
    if coefficients.ndim != 2:
        raise ValueError("O kernel precisa ser uma matriz 2D.")
    if coefficients.shape[0] % 2 == 0 or coefficients.shape[1] % 2 == 0:
        raise ValueError("As dimensões do kernel precisam ser ímpares.")

    pad_y = coefficients.shape[0] // 2
    pad_x = coefficients.shape[1] // 2
    if boundary == "constant":
        padded = np.pad(
            pixels,
            ((pad_y, pad_y), (pad_x, pad_x)),
            mode=boundary,
            constant_values=0.0,
        )
    else:
        padded = np.pad(pixels, ((pad_y, pad_y), (pad_x, pad_x)), mode=boundary)

    # Cada janela tem os pixels vizinhos que participam de uma saída y[n1,n2].
    windows = np.lib.stride_tricks.sliding_window_view(padded, coefficients.shape)
    flipped = coefficients[::-1, ::-1]
    return np.einsum("ijmn,mn->ij", windows, flipped, optimize=True)


def angular_frequency_grids(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Calcula as frequências digitais associadas aos bins da DFT 2D."""

    height, width = (int(shape[0]), int(shape[1]))
    if height < 1 or width < 1:
        raise ValueError("As dimensões da imagem precisam ser positivas.")
    omega_y = 2.0 * math.pi * np.fft.fftfreq(height)
    omega_x = 2.0 * math.pi * np.fft.fftfreq(width)
    return omega_y[:, np.newaxis], omega_x[np.newaxis, :]


def dft_filter_mask(
    shape: tuple[int, int],
    cutoff_omega: float,
    pass_type: PassType,
    direction: FrequencyDirection = "both",
) -> np.ndarray:
    """Monta uma máscara ideal para multiplicar o espectro da imagem."""

    cutoff = float(cutoff_omega)
    if cutoff <= 0.0 or cutoff > math.pi:
        raise ValueError("cutoff_omega must be in the interval (0, pi].")
    if pass_type not in ("lowpass", "highpass"):
        raise ValueError("pass_type must be 'lowpass' or 'highpass'.")
    if direction not in ("both", "horizontal"):
        raise ValueError("direction must be 'both' or 'horizontal'.")

    omega_y, omega_x = angular_frequency_grids(shape)
    if direction == "both":
        pass_region = (np.abs(omega_x) <= cutoff) & (np.abs(omega_y) <= cutoff)
    else:
        # A máscara horizontal independe de y, mas precisa ter o tamanho da DFT.
        pass_region = np.broadcast_to(np.abs(omega_x) <= cutoff, shape)

    if pass_type == "highpass":
        pass_region = ~pass_region
    return pass_region.astype(np.float64)


def apply_dft_filter(
    image: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filtra no domínio da frequência e devolve dados para explicar o processo."""

    pixels = np.asarray(image, dtype=np.float64)
    filter_mask = np.asarray(mask, dtype=np.float64)
    if pixels.ndim != 2:
        raise ValueError("A imagem precisa ser uma matriz 2D.")
    if filter_mask.shape != pixels.shape:
        raise ValueError("A máscara da DFT precisa ter o mesmo tamanho da imagem.")

    spectrum = np.fft.fft2(pixels)
    filtered_spectrum = spectrum * filter_mask
    filtered = np.fft.ifft2(filtered_spectrum).real
    return filtered, spectrum, filtered_spectrum


def spectrum_display(spectrum: np.ndarray) -> np.ndarray:
    """Transforma um espectro complexo em uma imagem visível."""

    magnitude = np.log1p(np.abs(np.fft.fftshift(spectrum)))
    return normalize_to_uint8(magnitude)


def mask_display(mask: np.ndarray) -> np.ndarray:
    """Centraliza a máscara da DFT para ficar alinhada ao espectro exibido."""

    return UINT8_MAX * np.fft.fftshift(np.asarray(mask, dtype=np.float64))


def _show_gray(axes: plt.Axes, pixels: np.ndarray, title: str) -> None:
    """Desenha uma imagem sem eixos, para os painéis ficarem limpos."""

    axes.imshow(pixels, cmap="gray", vmin=UINT8_MIN, vmax=UINT8_MAX, interpolation="nearest")
    axes.set_title(title, fontsize=10.5)
    axes.set_xticks([])
    axes.set_yticks([])


def _plot_kernel(axes: plt.Axes, kernel: np.ndarray, title: str) -> None:
    """Mostra kernels pequenos com cores e valores numéricos."""

    limit = float(np.max(np.abs(kernel)))
    axes.imshow(kernel, cmap="coolwarm", vmin=-limit, vmax=limit)
    axes.set_title(title, fontsize=10.5)
    axes.set_xticks(range(kernel.shape[1]))
    axes.set_yticks(range(kernel.shape[0]))
    for row in range(kernel.shape[0]):
        for column in range(kernel.shape[1]):
            axes.text(
                column,
                row,
                f"{kernel[row, column]:.3g}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#111827",
            )


def _save_summary_mosaic(
    image_dir: Path,
    original: np.ndarray,
    results: list[ProcessingResult],
) -> Path:
    """Salva uma visão geral para comparar todos os resultados rapidamente."""

    figure, axes = plt.subplots(3, 4, figsize=(15.0, 10.8), dpi=120)
    flat_axes = axes.ravel()
    _show_gray(flat_axes[0], original, "Original")
    for axis, result in zip(flat_axes[1:], results):
        suffix = " (zero=128)" if result.signed_output else ""
        _show_gray(axis, result.display_pixels, f"{result.number}. {result.title}{suffix}")
    for axis in flat_axes[len(results) + 1 :]:
        axis.axis("off")
    figure.suptitle("Trabalho 9.2 - resultados no domínio dos pixels", fontsize=16, fontweight="bold")
    figure.tight_layout()

    destination = image_dir / "results_9_2_mosaic.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return destination


def _save_frequency_panel(
    image_dir: Path,
    original: np.ndarray,
    result: ProcessingResult,
) -> Path:
    """Salva um painel que liga imagem, DFT, máscara e resultado final."""

    if result.mask is None or result.original_spectrum is None or result.filtered_spectrum is None:
        raise ValueError("Frequency result is missing mask or spectra.")

    figure, axes = plt.subplots(2, 3, figsize=(14.5, 8.3), dpi=120)
    _show_gray(axes[0, 0], original, "Imagem original")
    _show_gray(axes[0, 1], spectrum_display(result.original_spectrum), "Original DFT: log(1+|X|)")
    _show_gray(axes[0, 2], mask_display(result.mask), "Filtro H(k1,k2)")
    _show_gray(axes[1, 0], spectrum_display(result.filtered_spectrum), "DFT filtrada: log(1+|Y|)")
    _show_gray(axes[1, 1], result.display_pixels, "Resultado em pixels")
    axes[1, 2].axis("off")
    axes[1, 2].text(0.0, 0.95, result.description, va="top", fontsize=11, wrap=True)
    figure.suptitle(f"{result.number}. {result.title}", fontsize=15, fontweight="bold")
    figure.tight_layout()

    destination = image_dir / f"{result.number:02d}_{result.slug}_dft_panel.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return destination


def _add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    """Adiciona uma página textual simples ao relatório PDF."""

    figure = plt.figure(figsize=(8.27, 11.69), dpi=120)
    figure.patch.set_facecolor("white")
    figure.text(0.08, 0.93, title, fontsize=18, fontweight="bold", va="top")
    y = 0.875
    for line in lines:
        figure.text(0.08, y, line, fontsize=11.2, va="top", wrap=True)
        y -= 0.037 if line else 0.028
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def _add_summary_page(pdf: PdfPages, original: np.ndarray, results: list[ProcessingResult]) -> None:
    """Coloca no PDF o mosaico com os dez resultados."""

    figure, axes = plt.subplots(3, 4, figsize=(11.69, 8.27), dpi=120)
    flat_axes = axes.ravel()
    _show_gray(flat_axes[0], original, "Original")
    for axis, result in zip(flat_axes[1:], results):
        suffix = " (zero=128)" if result.signed_output else ""
        _show_gray(axis, result.display_pixels, f"{result.number}. {result.title}{suffix}")
    for axis in flat_axes[len(results) + 1 :]:
        axis.axis("off")
    figure.suptitle("Resumo dos 10 processamentos", fontsize=16, fontweight="bold")
    figure.tight_layout()
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def _add_spatial_page(pdf: PdfPages, original: np.ndarray, results: list[ProcessingResult]) -> None:
    """Cria a página que explica os filtros aplicados diretamente nos pixels."""

    figure, axes = plt.subplots(3, 3, figsize=(11.69, 11.69), dpi=120)
    spatial = results[:4]
    _show_gray(axes[0, 0], original, "Original")
    for axis, result in zip(axes.ravel()[1:5], spatial):
        suffix = " (zero=128)" if result.signed_output else ""
        _show_gray(axis, result.display_pixels, f"{result.number}. {result.title}{suffix}")
    for axis, result in zip(axes.ravel()[5:], spatial):
        if result.kernel is not None:
            _plot_kernel(axis, result.kernel, f"Kernel: {result.title}")
        else:
            axis.axis("off")
    figure.suptitle("Filtros espaciais por convolução 2D", fontsize=16, fontweight="bold")
    figure.tight_layout()
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def _add_frequency_page(pdf: PdfPages, original: np.ndarray, result: ProcessingResult) -> None:
    """Cria uma página do PDF para um filtro aplicado no domínio da DFT."""

    if result.mask is None or result.original_spectrum is None or result.filtered_spectrum is None:
        raise ValueError("Frequency result is missing mask or spectra.")

    figure, axes = plt.subplots(2, 3, figsize=(11.69, 8.27), dpi=120)
    _show_gray(axes[0, 0], original, "Imagem original")
    _show_gray(axes[0, 1], spectrum_display(result.original_spectrum), "DFT original")
    _show_gray(axes[0, 2], mask_display(result.mask), "Filtro H(k1,k2)")
    _show_gray(axes[1, 0], spectrum_display(result.filtered_spectrum), "DFT filtrada")
    _show_gray(axes[1, 1], result.display_pixels, "Resultado")
    axes[1, 2].axis("off")
    axes[1, 2].text(0.0, 0.96, result.description, va="top", fontsize=11.2, wrap=True)
    figure.suptitle(f"{result.number}. {result.title}", fontsize=16, fontweight="bold")
    figure.tight_layout()
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def _write_pdf_report(
    pdf_dir: Path,
    original: np.ndarray,
    results: list[ProcessingResult],
    source_label: str,
) -> Path:
    """Monta o relatório principal, juntando texto e figuras em um PDF."""

    destination = pdf_dir / "relatorio_trabalho_9_2_filtragem_imagens.pdf"
    with PdfPages(destination) as pdf:
        _add_text_page(
            pdf,
            "Trabalho 9.2 - Filtragem de imagens",
            [
                f"Imagem usada: {source_label}.",
                f"Tamanho: {original.shape[1]}x{original.shape[0]} pixels, monocromática, 8 bits por pixel.",
                "",
                "A filtragem espacial trabalha diretamente nos pixels: cada saída é uma soma ponderada dos vizinhos.",
                "Os filtros de média 3x3 e 7x7 suavizam a imagem porque substituem cada ponto por uma média local.",
                "Os passa-altas são construídos como impulso menos passa-baixas, então removem regiões constantes.",
                "Quando a saída pode ser negativa, somamos 128 apenas para visualizar o zero como cinza médio.",
                "",
                "Na filtragem pela DFT, a imagem é levada para a frequência, multiplicada por uma máscara e trazida de volta.",
                "As páginas dos itens 5 a 10 mostram a imagem, o espectro original, a máscara, o espectro filtrado e o resultado.",
                "Assim dá para comparar o que foi removido no espectro com o efeito que aparece nos pixels.",
            ],
        )
        _add_spatial_page(pdf, original, results)
        _add_summary_page(pdf, original, results)
        for result in results[4:]:
            _add_frequency_page(pdf, original, result)
    return destination


def _write_text_report(
    output_root: Path,
    original: np.ndarray,
    results: list[ProcessingResult],
    source_label: str,
    pdf_report: Path,
) -> Path:
    """Grava um índice textual leve para quem quiser localizar arquivos rápido."""

    lines = [
        "RELATÓRIO AUXILIAR - FILTRAGEM DE IMAGENS",
        "",
        f"Imagem: {source_label}",
        f"Tamanho: {original.shape[1]}x{original.shape[0]} pixels",
        "Profundidade: 8 bits por pixel, monocromática",
        f"PDF: {pdf_report}",
        "",
        "Processamentos:",
    ]
    for result in results:
        output_name = result.output_path.name if result.output_path else "(não salvo)"
        lines.append(f"{result.number:02d}. {result.title}: {output_name}")
        if result.signed_output:
            lines.append("    Visualização salva com deslocamento +128 para representar valores negativos.")
        if result.mask_path:
            lines.append(f"    Máscara DFT: {result.mask_path.name}")
        if result.filtered_spectrum_path:
            lines.append(f"    Espectro filtrado: {result.filtered_spectrum_path.name}")

    destination = output_root / "relatorio_trabalho_9_2.txt"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def run_work(
    output_root: str | Path = "output",
    input_path: str | Path | None = None,
    size: int = 512,
) -> Path:
    """Executa o fluxo completo e devolve o caminho do relatório PDF."""

    output = Path(output_root)
    image_dir = output / "images"
    pdf_dir = output / "pdf"
    image_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # A imagem gerada é a opção de demonstração: ela dispensa arquivos externos
    # e ainda contém detalhes suficientes para exercitar todos os filtros.
    if input_path is None:
        original = generate_standard_test_image(size=size)
        source_label = f"imagem de teste padrão gerada pelo próprio projeto ({size}x{size})"
    else:
        original = read_grayscale_image(input_path)
        source_label = str(Path(input_path).resolve())

    write_grayscale_png(image_dir / "00_imagem_teste_original.png", original)

    h3 = average_kernel(3)
    h7 = average_kernel(7)
    hp3 = inverse_highpass_kernel(3)
    hp7 = inverse_highpass_kernel(7)
    # Primeira metade: filtros locais aplicados diretamente sobre a vizinhança.
    spatial_specs = (
        (1, "passa_baixas_media_3x3", "Passa-baixas 3x3", "h3: media aritmetica 3x3.", h3, False),
        (2, "passa_baixas_media_7x7", "Passa-baixas 7x7", "h7: media aritmetica 7x7.", h7, False),
        (3, "passa_altas_inverso_3x3", "Passa-altas 3x3", "h'3 = delta - h3.", hp3, True),
        (4, "passa_altas_inverso_7x7", "Passa-altas 7x7", "h'7 = delta - h7.", hp7, True),
    )

    results: list[ProcessingResult] = []
    for number, slug, title, description, kernel, signed in spatial_specs:
        pixels = convolve2d_same(original, kernel)
        display = display_signed_pixels(pixels) if signed else pixels
        result = ProcessingResult(
            number=number,
            slug=slug,
            title=title,
            description=description,
            pixels=pixels,
            display_pixels=display,
            signed_output=signed,
            kernel=kernel,
        )
        result.output_path = image_dir / f"{number:02d}_{slug}.png"
        write_grayscale_png(result.output_path, result.display_pixels)
        results.append(result)

    # Segunda metade: filtros ideais definidos por máscaras no domínio da DFT.
    dft_specs = (
        (5, "dft_passa_baixas_pi_2_xy", "DFT passa-baixas pi/2 em x e y", math.pi / 2.0, "lowpass", "both", False),
        (6, "dft_passa_baixas_pi_4_xy", "DFT passa-baixas pi/4 em x e y", math.pi / 4.0, "lowpass", "both", False),
        (7, "dft_passa_altas_pi_2_xy", "DFT passa-altas pi/2 em x e y", math.pi / 2.0, "highpass", "both", True),
        (8, "dft_passa_altas_pi_4_xy", "DFT passa-altas pi/4 em x e y", math.pi / 4.0, "highpass", "both", True),
        (9, "dft_passa_baixas_pi_8_horizontal", "DFT passa-baixas pi/8 horizontal", math.pi / 8.0, "lowpass", "horizontal", False),
        (10, "dft_passa_altas_pi_8_horizontal", "DFT passa-altas pi/8 horizontal", math.pi / 8.0, "highpass", "horizontal", True),
    )

    original_spectrum_path: Path | None = None
    for number, slug, title, cutoff, pass_type, direction, signed in dft_specs:
        mask = dft_filter_mask(original.shape, cutoff, pass_type, direction)
        pixels, original_spectrum, filtered_spectrum = apply_dft_filter(original, mask)
        display = display_signed_pixels(pixels) if signed else pixels
        direction_text = "horizontal e vertical" if direction == "both" else "horizontal"
        pass_text = "passa-baixas" if pass_type == "lowpass" else "passa-altas"
        description = (
            f"Filtro ideal {pass_text} no domínio da DFT, com corte omega_c = "
            f"{cutoff / math.pi:.3g} pi na direção {direction_text}. "
            "A máscara multiplica ponto a ponto o espectro da imagem."
        )
        result = ProcessingResult(
            number=number,
            slug=slug,
            title=title,
            description=description,
            pixels=pixels,
            display_pixels=display,
            signed_output=signed,
            mask=mask,
            original_spectrum=original_spectrum,
            filtered_spectrum=filtered_spectrum,
        )
        result.output_path = image_dir / f"{number:02d}_{slug}.png"
        result.mask_path = image_dir / f"{number:02d}_{slug}_filtro_dft.png"
        result.filtered_spectrum_path = image_dir / f"{number:02d}_{slug}_dft_filtrada.png"
        write_grayscale_png(result.output_path, result.display_pixels)
        write_grayscale_png(result.mask_path, mask_display(mask))
        write_grayscale_png(result.filtered_spectrum_path, spectrum_display(filtered_spectrum))
        if original_spectrum_path is None:
            original_spectrum_path = image_dir / "00_imagem_teste_dft_original.png"
            write_grayscale_png(original_spectrum_path, spectrum_display(original_spectrum))
        result.panel_path = _save_frequency_panel(image_dir, original, result)
        results.append(result)

    _save_summary_mosaic(image_dir, original, results)
    pdf_report = _write_pdf_report(pdf_dir, original, results, source_label)
    _write_text_report(output, original, results, source_label, pdf_report)
    return pdf_report
