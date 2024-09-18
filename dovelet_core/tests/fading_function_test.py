import pytest


import dovelet_core as core


@pytest.mark.parametrize(
    "fade_function",
    [
        core.FadingFunction.LINEAR,
        core.FadingFunction.COSINE,
        core.FadingFunction.COSINE_SQUARE,
        core.FadingFunction.QUADRATIC,
        core.FadingFunction.CUBIC,
        core.FadingFunction.SQUARE_ROOT,
        core.FadingFunction.EXPONENTIAL,
        core.FadingFunction.LOGARITHMIC,
    ],
)
def test_fading_function(fade_function):
    assert core.fading_function(0.0, core.FadingDirection.FADE_IN, fade_function) == 0.0
    assert core.fading_function(0.5, core.FadingDirection.FADE_IN, fade_function) < 1.0
    assert core.fading_function(0.5, core.FadingDirection.FADE_IN, fade_function) > 0.0
    assert core.fading_function(1.0, core.FadingDirection.FADE_IN, fade_function) == 1.0

    assert (
        core.fading_function(0.0, core.FadingDirection.FADE_OUT, fade_function) == 1.0
    )
    assert core.fading_function(0.5, core.FadingDirection.FADE_OUT, fade_function) < 1.0
    assert core.fading_function(0.5, core.FadingDirection.FADE_OUT, fade_function) > 0.0
    assert (
        core.fading_function(1.0, core.FadingDirection.FADE_OUT, fade_function) == 0.0
    )
