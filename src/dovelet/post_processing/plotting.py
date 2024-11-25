# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import pyfar as pf
from matplotlib import pyplot as plt

from dovelet.post_processing.base import PostProcessingStep

if TYPE_CHECKING:
    from pathlib import Path

    from dovelet.application.__main__ import DoveletConfig

log = logging.getLogger("post_processing.plot")


class PlottingBase(PostProcessingStep):
    """Base class for plotting post processing steps."""

    output_filename: Path
    """Path to the output file."""
    plot_arguments: dict
    """Additional arguments for the plot."""
    normalize: bool
    """If true, normalize the time signal."""

    def __init__(self, output_filename: Path, plot_arguments: dict | None, *, normalize: bool):
        self.output_filename = output_filename

        self.plot_arguments = plot_arguments or {}

        self.normalize = normalize


class Time(PlottingBase):
    """Post processing step to plot the time signal.

    This post processing step plots the time signal of the auralization.
    """

    def __init__(self, output_filename: Path, plot_arguments: dict | None, *, normalize: bool):
        super().__init__(output_filename, plot_arguments, normalize=normalize)

    def process(
        self,
        auralization: pf.Signal,
        config: DoveletConfig,
        **kwargs,  # noqa: ARG002
    ):
        """Plot the time signal.

        Args:
            auralization: The auralization to process.
            config: The configuration for the post processing step.
        """

        if config.working_dir is None:
            msg = "Working directory is not set."
            raise ValueError(msg)

        flattened = auralization.flatten()

        num_channel = flattened.cshape[0]

        fig, ax = plt.subplots(num_channel, 1, figsize=(10, 5 * num_channel))  # type: ignore

        if num_channel == 1:
            ax = [ax]

        if self.normalize:
            auralization = pf.dsp.normalize(auralization)

        for i in range(num_channel):
            pf.plot.time(auralization, ax=ax[i], **self.plot_arguments)  # type: ignore
            ax[i].set_title(f"Channel {i + 1}")  # type: ignore

        fig.savefig(config.working_dir / self.output_filename)

        log.info(
            "Time signal plotted and saved to %s.",
            config.working_dir / self.output_filename,
        )


class Spectrogram(PlottingBase):
    """Post processing step to plot the spectrogram.

    This post processing step plots the spectrogram of the auralization.
    """

    freq_scale: Literal["log", "linear"]
    """Frequency scale for the spectrogram.

    Either "log" or "linear"."""
    clim: tuple[float, float]
    """Color-bar limits for the spectrogram."""
    window_length: int
    """Length of the window for the spectrogram."""
    overlap: float
    """Overlap of the windows for the spectrogram."""

    def __init__(
        self,
        output_filename: Path,
        plot_arguments: dict | None,
        freq_scale: Literal["log", "linear"] = "linear",
        clim: tuple[float, float] = (-60, 0),
        window_length: int = 4096,
        overlap: float = 0.75,
        *,
        normalize: bool,
    ):
        super().__init__(output_filename, plot_arguments, normalize=normalize)

        self.freq_scale = freq_scale
        self.clim = clim
        self.window_length = window_length
        self.overlap = overlap

    def process(
        self,
        auralization: pf.Signal,
        config: DoveletConfig,
        **kwargs,  # noqa: ARG002
    ):
        """Plot the spectrogram.

        Args:
            auralization: The auralization to process.
            config: The configuration for the post processing step.
        """
        if config.working_dir is None:
            msg = "Working directory is not set."
            raise ValueError(msg)

        flattened = auralization.flatten()
        flattened.fft_norm = "power"

        num_channel = flattened.cshape[0]

        fig, ax = plt.subplots(num_channel, 1, figsize=(10, 5 * num_channel))  # type: ignore

        if num_channel == 1:
            ax = [ax]

        if self.normalize:
            auralization = pf.dsp.normalize(auralization)

        for i in range(num_channel):
            _, qm, _ = pf.plot.spectrogram(
                auralization,
                freq_scale=self.freq_scale,
                window_length=self.window_length,
                window_overlap_fct=self.overlap,
                ax=ax[i],  # type: ignore
                **self.plot_arguments,
            )
            qm.set_rasterized(True)
            qm.set_clim(self.clim)
            ax[i].set_title(f"Channel {i + 1}")  # type: ignore
            ax[i].grid(False)  # type: ignore

        fig.savefig(config.working_dir / self.output_filename)

        log.info(
            "Spectrogram plotted and saved to %s.",
            config.working_dir / self.output_filename,
        )
