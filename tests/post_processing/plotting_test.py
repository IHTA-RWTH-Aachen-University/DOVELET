# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest import mock

import pyfar as pf
import pytest

from dovelet.application.__main__ import DoveletConfig
from dovelet.post_processing.plotting import Time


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

    time_plot = Time(output_filename, plot_arguments, normalize=False)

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
