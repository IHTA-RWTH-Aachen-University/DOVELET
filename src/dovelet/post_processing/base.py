# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import pyfar as pf

from dovelet.application.__main__ import DoveletConfig


class PostProcessingStep(ABC):
    """
    Abstract base class for post processing steps.
    """

    @abstractmethod
    def process(self, auralization: pf.Signal, config: DoveletConfig, **kwargs: None) -> None:
        """
        Abstract method to run the post-processing.

        Args:
            auralization: The auralization to process.
            config: The configuration of the auralization
        """
