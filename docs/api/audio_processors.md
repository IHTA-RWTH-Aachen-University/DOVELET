# Audio Processors

## Interfaces

::: dovelet.audio_processor.base.AudioProcessor

::: dovelet.audio_processor.base.DelayProcessor

::: dovelet.audio_processor.base.FilterProcessor

::: dovelet.audio_processor.base.GainProcessor

## Concrete classes

::: dovelet.audio_processor.ihta_convolver.IHTAConvolver
    options:
      members:
        - process
        - _update_filter
        - block_size
        - filter_spec
        - sample_rate
        - fading_length
        - exchange_function

::: dovelet.audio_processor.ihta_filter_bank.IHTAFilterBank

::: dovelet.audio_processor.ihta_simovdl.IHTASimoVDL

::: dovelet.audio_processor.ihta_stateful_gain.IHTAStatefulSmoothedGain

::: dovelet.audio_processor.dovelet_gain.DoveletGain

## Pipeline

::: dovelet.audio_processor.pipeline.Pipeline

::: dovelet.audio_processor.pipeline.AuralizationParameters
