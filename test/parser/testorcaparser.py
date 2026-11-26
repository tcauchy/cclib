# Copyright (c) 2025-2026, the cclib development team
#
# This file is part of cclib (http://cclib.github.io) and is distributed under
# the terms of the BSD 3-Clause License.
import io

from cclib.parser.orcaparser import ORCA

import pytest


@pytest.mark.parametrize(
    "line, weight, coefficient",
    [
        ("    32a ->  38a  :     0.045759 (c= -0.21391281)", "0.045759", "-0.21391281"),
        ("    17a ->  20a  :     0.061720", "0.061720", None),
        # RPA with a printing threshold below the default (tprint 1e-6): X^2 - Y^2 < 0
        ("     4a ->   9a  :    -0.000071 ", "-0.000071", None),
    ],
)
def test_singly_excited_configuration(line: str, weight: str, coefficient: str | None) -> None:
    parser = ORCA(io.StringIO(""))
    parser.before_parsing()
    match = parser.re_singly_excited_configuration.match(line)
    assert match is not None
    assert match["weight"] == weight
    assert match["coefficient"] == coefficient
