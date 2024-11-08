# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import shutil

import pytest

import dovelet.application.paths2nc as p2n


def test_main_valid_args(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.paths2nc.paths2nc", autospec=True)

    p2n.main()

    assert p2n.paths2nc.called


def test_main_invalid_output_dir(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output_dir"
    output_dir.mkdir()

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_dir)])

    with pytest.raises(ValueError, match="Output must be a file, not a directory"):
        p2n.main()


def test_main_invalid_input_file(mocker, tmp_path):
    input_file = tmp_path / "input_file.json"
    input_file.touch()
    output_file = tmp_path / "output.nc"

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_file), "-o", str(output_file)])

    with pytest.raises(ValueError, match="Input must be a directory, not a file"):
        p2n.main()


def test_main_output_file_exists_no_force(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"
    output_file.touch()

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_file)])

    with pytest.raises(FileExistsError, match="Output file already exists"):
        p2n.main()


def test_main_output_file_exists_with_force(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"
    output_file.touch()

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_file), "-f"])
    mocker.patch("dovelet.application.paths2nc.paths2nc", autospec=True)

    p2n.main()

    assert p2n.paths2nc.called


def test_main_invalid_output_extension(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.txt"

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.paths2nc.paths2nc", autospec=True)

    p2n.main()

    assert p2n.paths2nc.called
    assert p2n.paths2nc.call_args[0][1].suffix == ".nc"


def test_main_create_output_parent_dir(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "nonexistent_dir" / "output.nc"

    mocker.patch("sys.argv", ["paths2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.paths2nc.paths2nc", autospec=True)

    p2n.main()

    assert p2n.paths2nc.called
    assert output_file.parent.exists()


def test_paths2nc_no_matlab(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"

    mocker.patch("shutil.which", return_value=None)

    with pytest.warns(match="Matlab is not available on the path; no filter will be created"):
        p2n.paths2nc(input_dir, output_file)


def test_paths2nc_matlab_error(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"

    mocker.patch("shutil.which", return_value="/usr/bin/matlab")
    mocker.patch("subprocess.run", return_value=mocker.Mock(returncode=1, stderr=b"Matlab error"))
    mocker.patch("dovelet.application.paths2nc.json2nc")

    with pytest.raises(RuntimeError, match="Matlab error: Matlab error"):
        p2n.paths2nc(input_dir, output_file)

    p2n.json2nc.assert_not_called()


def test_paths2nc_success(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"

    mocker.patch("shutil.which", return_value="/usr/bin/matlab")
    mocker.patch("subprocess.run", return_value=mocker.Mock(returncode=0))
    mocker.patch("dovelet.application.paths2nc.json2nc")
    mocker.patch("shutil.rmtree")

    p2n.paths2nc(input_dir, output_file)

    p2n.json2nc.assert_called_once_with(mocker.ANY, output_file)
    shutil.rmtree.assert_called_once_with(mocker.ANY)
