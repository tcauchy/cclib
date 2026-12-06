# Copyright (c) 2025-2026, the cclib development team
#
# This file is part of cclib (http://cclib.github.io) and is distributed under
# the terms of the BSD 3-Clause License.
from pathlib import Path

import cclib

import numpy
import pytest


__datadir__ = Path(__file__).resolve().parent.parent.parent / "data" / "ORCA"


@pytest.mark.parametrize(
    "filename",
    [
        # "The origin for moment calculation is the CENTER OF MASS  = ( 3.400657, ...)"
        "basicORCA5.0/water_mp2.out",
        # "Position of electric origin             ...     3.400657     2.365003     0.847905"
        "basicORCA6.0/water_mp2.out",
        # "Position of electric origin ... (  3.4007,  2.3650,  0.8479)", then as above
        "basicORCA6.0/water_ccsd.out",
    ],
)
def test_moments_reference_is_the_center_of_mass(filename: str) -> None:
    """The reference point of the moments is the center of mass, in Angstrom like atomcoords.

    ORCA prints it in bohr; it was kept in bohr until ORCA 5 and not parsed since ORCA 6.
    """
    data = cclib.io.ccread(str(__datadir__ / filename))
    masses = numpy.asarray(data.atommasses)
    center_of_mass = masses @ data.atomcoords[-1] / masses.sum()
    numpy.testing.assert_allclose(data.moments[0], center_of_mass, atol=1.0e-4)
