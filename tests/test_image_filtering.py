"""Testes das propriedades matemáticas que sustentam o projeto."""

from __future__ import annotations

import math
import unittest

import numpy as np

from image_filtering import (
    apply_dft_filter,
    average_kernel,
    convolve2d_same,
    dft_filter_mask,
    generate_standard_test_image,
    inverse_highpass_kernel,
)


class SpatialKernelTests(unittest.TestCase):
    """Confere as propriedades esperadas dos filtros aplicados nos pixels."""

    def test_average_and_highpass_sums(self) -> None:
        """O passa-baixas preserva DC; o passa-altas remove DC."""

        for size in (3, 7):
            lowpass = average_kernel(size)
            highpass = inverse_highpass_kernel(size)
            self.assertAlmostEqual(float(np.sum(lowpass)), 1.0)
            self.assertAlmostEqual(float(np.sum(highpass)), 0.0)
            self.assertAlmostEqual(highpass[size // 2, size // 2], 1.0 - 1.0 / (size * size))

    def test_lowpass_keeps_constant_image(self) -> None:
        """Médias locais não devem alterar uma imagem totalmente constante."""

        image = np.full((16, 16), 73.0, dtype=np.float64)
        output = convolve2d_same(image, average_kernel(7))
        np.testing.assert_allclose(output, image, atol=1.0e-14)

    def test_highpass_removes_constant_image(self) -> None:
        """Um passa-altas deve zerar regiões sem variação."""

        image = np.full((16, 16), 73.0, dtype=np.float64)
        output = convolve2d_same(image, inverse_highpass_kernel(7))
        np.testing.assert_allclose(output, 0.0, atol=1.0e-12)


class DftMaskTests(unittest.TestCase):
    """Verifica as máscaras ideais usadas no domínio da DFT."""

    def test_lowpass_and_highpass_are_complements(self) -> None:
        """Passa-baixas e passa-altas complementares devem somar 1."""

        shape = (32, 48)
        lowpass = dft_filter_mask(shape, math.pi / 4.0, "lowpass", "both")
        highpass = dft_filter_mask(shape, math.pi / 4.0, "highpass", "both")
        np.testing.assert_allclose(lowpass + highpass, 1.0)
        self.assertEqual(lowpass[0, 0], 1.0)
        self.assertEqual(highpass[0, 0], 0.0)

    def test_horizontal_mask_has_image_shape(self) -> None:
        """Mesmo dependendo só de x, a máscara precisa cobrir toda a DFT 2D."""

        shape = (32, 48)
        mask = dft_filter_mask(shape, math.pi / 8.0, "lowpass", "horizontal")
        self.assertEqual(mask.shape, shape)
        np.testing.assert_allclose(mask[0], mask[-1])

    def test_highpass_removes_constant_image(self) -> None:
        """Remover o bin DC deve anular uma imagem constante."""

        image = np.full((32, 32), 128.0, dtype=np.float64)
        mask = dft_filter_mask(image.shape, math.pi / 2.0, "highpass", "both")
        filtered, _, _ = apply_dft_filter(image, mask)
        np.testing.assert_allclose(filtered, 0.0, atol=1.0e-12)


class GeneratedImageTests(unittest.TestCase):
    """Protege a imagem de demonstração usada quando não há entrada externa."""

    def test_generated_image_respects_assignment_constraints(self) -> None:
        """A imagem gerada deve ser monocromática, 512x512 e caber em 8 bits."""

        image = generate_standard_test_image()
        self.assertEqual(image.shape, (512, 512))
        self.assertGreaterEqual(float(np.min(image)), 0.0)
        self.assertLessEqual(float(np.max(image)), 255.0)


if __name__ == "__main__":
    unittest.main()
