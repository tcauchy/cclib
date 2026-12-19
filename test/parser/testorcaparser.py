# Copyright (c) 2025-2026, the cclib development team
#
# This file is part of cclib (http://cclib.github.io) and is distributed under
# the terms of the BSD 3-Clause License.
import io
from pathlib import Path

import cclib
import numpy
import pytest
from cclib.parser import utils
from cclib.parser.orcaparser import ORCA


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


# Spectrum sections of an ORCA 6.1 TDDFT calculation (tda false, PBE0/def2-SVP) on the chiral
# molecule CHFClBr, first three states: the rotatory strengths are not zero, so that the units
# and signs of the transition dipoles can be checked.
CHIRAL_SPECTRA = """\
                         Program Version 6.1.0-f.0  -   RELEASE   -

----------------------------------------------------------------------------------------------------
                     ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
----------------------------------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(D2)      D2        DX        DY        DZ
                      (eV)      (cm-1)    (nm)                 (au**2)    (au)      (au)      (au)
----------------------------------------------------------------------------------------------------
  0-1A  ->  1-1A    6.214495   50123.3   199.5   0.006486955   0.04261   0.20413  -0.03036   0.00378
  0-1A  ->  2-1A    6.324904   51013.8   196.0   0.001286472   0.00830  -0.07424  -0.05144   0.01199
  0-1A  ->  3-1A    7.167899   57813.0   173.0   0.032946659   0.18761   0.42179   0.06583   0.07326

----------------------------------------------------------------------------------------------------
                     ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS
----------------------------------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength fosc(P2)      P2        PX        PY        PZ
                      (eV)      (cm-1)    (nm)                 (au**2)    (au)      (au)      (au)
----------------------------------------------------------------------------------------------------
  0-1A  ->  1-1A    6.214495   50123.3   199.5   0.006318784   0.00216  -0.04494   0.01195   0.00132
  0-1A  ->  2-1A    6.324904   51013.8   196.0   0.001444130   0.00050   0.02021   0.00875   0.00429
  0-1A  ->  3-1A    7.167899   57813.0   173.0   0.030811160   0.01217  -0.10476  -0.02311  -0.02578

------------------------------------------------------------------------------------------
                     CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
------------------------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength    R        MX        MY        MZ
                      (eV)      (cm-1)    (nm)   (1e40*cgs)   (au)      (au)      (au)
------------------------------------------------------------------------------------------
  0-1A  ->  1-1A    6.214495   50123.3   199.5    0.37453  -0.03926  -0.18578   0.41773
  0-1A  ->  2-1A    6.324904   51013.8   196.0   -1.63744   0.07691  -0.22725  -0.20901
  0-1A  ->  3-1A    7.167899   57813.0   173.0    6.90083  -0.00185  -0.26958   0.05308

------------------------------------------------------------------------------------------
                     CD SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS
------------------------------------------------------------------------------------------
     Transition      Energy     Energy  Wavelength    R        MX        MY        MZ
                      (eV)      (cm-1)    (nm)   (1e40*cgs)   (au)      (au)      (au)
------------------------------------------------------------------------------------------
  0-1A  ->  1-1A    6.214495   50123.3   199.5    0.19539  -0.03926  -0.18578   0.41773
  0-1A  ->  2-1A    6.324904   51013.8   196.0   -2.70019   0.07691  -0.22725  -0.20901
  0-1A  ->  3-1A    7.167899   57813.0   173.0    9.04761  -0.00185  -0.26958   0.05308
"""

# R (1e-40 cgs) of a transition dipole of 1 e bohr parallel to a magnetic one of 1 Bohr magneton
ROTATORY_UNIT = 235.72


def test_chiral_transition_dipoles() -> None:
    """The magnetic transition dipoles are stored in Bohr magnetons (twice the atomic units printed
    by ORCA), as for Gaussian: R(length) = -235.7 mu.m, and the velocity dipoles p give the
    rotatory strengths of the velocity gauge, R(velocity) = 235.7 p.m / E (both printed by ORCA)."""
    data = ORCA(io.StringIO(CHIRAL_SPECTRA), loglevel=50).parse()
    mu, p, m = (numpy.asarray(x) for x in (data.etdips, data.etveldips, data.etmagdips))
    assert mu.shape == p.shape == m.shape == (3, 3)
    numpy.testing.assert_allclose(m[0], [-0.07852, -0.37156, 0.83546])
    numpy.testing.assert_allclose(p[2], [-0.10476, -0.02311, -0.02578])
    numpy.testing.assert_allclose(
        -ROTATORY_UNIT * numpy.sum(mu * m, axis=1), data.etrotats, atol=1.0e-3
    )
    energies = utils.convertor(numpy.asarray(data.etenergies), "wavenumber", "hartree")
    numpy.testing.assert_allclose(
        ROTATORY_UNIT * numpy.sum(p * m, axis=1) / energies,
        [0.19539, -2.70019, 9.04761],
        atol=5.0e-3,
    )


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


def test_opencosmors_coordinates() -> None:
    """The openCOSMO-RS module prints the solute and then the solvent, without the dashed
    line under "CARTESIAN COORDINATES (ANGSTROEM)": the coordinates are those of the solute,
    with every atom."""
    data = cclib.io.ccread(__datadir__ / "basicORCA6.1/water_opencosmors.out")
    assert data.natom == 3
    assert list(data.atomnos) == [8, 1, 1]
    assert len(data.atomcoords) == 1
    assert abs(data.atomcoords[0][0][2] - 0.1173) < 1.0e-6


def test_frequency_scale_factor() -> None:
    """%freq ScalFreq 0.97: ORCA prints the frequencies already scaled, and uses them for the
    thermochemistry, so the zero-point energy is half their sum."""
    data = cclib.io.ccread(__datadir__ / "basicORCA7.0/water_hf_freq_scalfreq.log")
    assert data.metadata["thermochemistry_frequency_scale_factor"] == 0.97
    assert data.metadata["vibfreqs_scale_factor"] == 0.97
    zpve = 0.5 * utils.convertor(sum(data.vibfreqs), "wavenumber", "hartree")
    assert abs(data.zpve - zpve) < 1.0e-6
