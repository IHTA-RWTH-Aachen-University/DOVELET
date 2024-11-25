# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest import mock

import pyfar as pf
import pytest

from dovelet.application.__main__ import DoveletConfig
from dovelet.post_processing.plotting import Spectrogram, Time


def test_time_process_normalize():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"color": "blue"}

    time_plot = Time(output_filename, plot_arguments, normalize=True)

    with (
        mock.patch("pyfar.plot.time") as mock_plot_time,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, mock_axes)

        time_plot.process(auralization, config)

        mock_plot_time.assert_called_once()
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_time.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["color"] == "blue"
        mock_normalize.assert_called_once()


def test_time_process_no_normalize():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"color": "blue"}

    time_plot = Time(output_filename, plot_arguments, normalize=False)

    with (
        mock.patch("pyfar.plot.time") as mock_plot_time,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, mock_axes)

        time_plot.process(auralization, config)

        mock_plot_time.assert_called_once()
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_time.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["color"] == "blue"
        mock_normalize.assert_not_called()


def test_time_process_multiple_channels():
    auralization = pf.Signal([[1, 2, 3], [4, 5, 6]], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"color": "blue"}

    time_plot = Time(output_filename, plot_arguments, normalize=True)

    with (
        mock.patch("pyfar.plot.time") as mock_plot_time,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, [mock_axes] * 2)

        time_plot.process(auralization, config)

        mock_plot_time.assert_called()
        assert mock_plot_time.call_count == 2
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_time.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["color"] == "blue"
        mock_normalize.assert_called()
        assert mock_normalize.call_count == 1


def test_time_process_no_working_dir():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = None
    output_filename = Path("output.png")
    plot_arguments = {"color": "blue"}

    time_plot = Time(output_filename, plot_arguments, normalize=False)

    with pytest.raises(ValueError, match="Working directory is not set."):
        time_plot.process(auralization, config)


def test_spectrogram_process_normalize():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"cmap": "viridis"}

    spectrogram_plot = Spectrogram(output_filename, plot_arguments, normalize=True)

    with (
        mock.patch("pyfar.plot.spectrogram") as mock_plot_spectrogram,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, mock_axes)
        mock_plot_spectrogram.return_value = mock_axes, mock.Mock(), mock.Mock()
        spectrogram_plot.process(auralization, config)

        mock_plot_spectrogram.assert_called_once()
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_spectrogram.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["cmap"] == "viridis"
        mock_normalize.assert_called_once()


def test_spectrogram_process_custom_ctor():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"cmap": "viridis"}
    freq_scale = "log"
    window_size = 1024
    overlap = 0.5
    clim = (-120, -20)

    spectrogram_plot = Spectrogram(
        output_filename,
        plot_arguments,
        normalize=False,
        freq_scale=freq_scale,
        window_length=window_size,
        overlap=overlap,
        clim=clim,
    )

    with (
        mock.patch("pyfar.plot.spectrogram") as mock_plot_spectrogram,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, mock_axes)
        mock_plot_spectrogram.return_value = mock_axes, mock.Mock(), mock.Mock()

        spectrogram_plot.process(auralization, config)

        mock_plot_spectrogram.assert_called_once()
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_spectrogram.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["cmap"] == "viridis"
        assert kwargs["freq_scale"] == freq_scale
        assert kwargs["window_length"] == window_size
        assert kwargs["window_overlap_fct"] == overlap
        mock_normalize.assert_not_called()
        assert spectrogram_plot.clim == clim


def test_spectrogram_process_multiple_channels():
    auralization = pf.Signal([[1, 2, 3], [4, 5, 6]], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = Path("/tmp")  # noqa: S108
    output_filename = Path("output.png")
    plot_arguments = {"cmap": "viridis"}

    spectrogram_plot = Spectrogram(output_filename, plot_arguments, normalize=True)

    with (
        mock.patch("pyfar.plot.spectrogram") as mock_plot_spectrogram,
        mock.patch("matplotlib.pyplot.subplots") as mock_subplots,
        mock.patch("matplotlib.figure.Figure") as mock_figure,
        mock.patch("matplotlib.axes.Axes") as mock_axes,
        mock.patch("pyfar.dsp.normalize") as mock_normalize,
    ):
        mock_subplots.return_value = (mock_figure, [mock_axes] * 2)
        mock_plot_spectrogram.return_value = mock_axes, mock.Mock(), mock.Mock()

        spectrogram_plot.process(auralization, config)

        mock_plot_spectrogram.assert_called()
        assert mock_plot_spectrogram.call_count == 2
        mock_figure.savefig.assert_called_once_with(config.working_dir / output_filename)
        _, kwargs = mock_plot_spectrogram.call_args
        assert kwargs["ax"] == mock_axes
        assert kwargs["cmap"] == "viridis"
        mock_normalize.assert_called()
        assert mock_normalize.call_count == 1


def test_spectrogram_process_no_working_dir():
    auralization = pf.Signal([1, 2, 3], 44100)
    config = mock.Mock(spec=DoveletConfig)
    config.working_dir = None
    output_filename = Path("output.png")
    plot_arguments = {"cmap": "viridis"}

    spectrogram_plot = Spectrogram(output_filename, plot_arguments, normalize=False)

    with pytest.raises(ValueError, match="Working directory is not set."):
        spectrogram_plot.process(auralization, config)
