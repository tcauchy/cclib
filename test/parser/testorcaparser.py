# Copyright (c) 2025-2026, the cclib development team
#
# This file is part of cclib (http://cclib.github.io) and is distributed under
# the terms of the BSD 3-Clause License.
from pathlib import Path

import cclib

import pytest


__datadir__ = Path(__file__).resolve().parent.parent.parent / "data" / "ORCA"


@pytest.mark.parametrize(
    "filename,solvent_model,solvent_name",
    [
        # ! IEFPCM SOLVENT(toluene)
        ("basicORCA7.0/water_hf_solvent_moist_iefpcm.log", "IEFPCM", "toluene"),
        # ! CPCM(toluene) SVDW-DROP: CPCM run through MOIST because of the MOIST cavity
        ("basicORCA7.0/water_hf_solvent_moist_cpcm.log", "CPCM", "toluene"),
        # %moist / %solvent / Name "toluene"
        ("basicORCA7.0/water_hf_solvent_moist_named_block.log", "IEFPCM", "toluene"),
        # %moist / %solvent with Epsilon and Refrac only: no name to report
        ("basicORCA7.0/water_hf_solvent_moist_block.log", "IEFPCM", None),
    ],
)
def test_moist_solvent_name(filename: str, solvent_model: str, solvent_name: "str | None") -> None:
    """The MOIST block does not print the solvent, which is read from the echoed input."""
    data = cclib.io.ccread(__datadir__ / filename)
    assert data.metadata["solvent_model"] == solvent_model
    assert data.metadata.get("solvent_name") == solvent_name


def test_moist_several_components() -> None:
    """A continuum model with the GOSTSHYP pressure model, printed "IEF-PCM + GOSTSHYP"."""
    data = cclib.io.ccread(__datadir__ / "basicORCA7.0/water_hf_solvent_moist_gostshyp.log")
    assert data.metadata["solvent_model"] == "IEFPCM+GOSTSHYP"
    assert data.metadata["solvent_name"] == "toluene"
    assert abs(data.metadata["solvent_params"]["epsilon"] - 2.3741) < 1.0e-4
