# Copyright (c) 2025, the cclib development team
#
# This file is part of cclib (http://cclib.github.io) and is distributed under
# the terms of the BSD 3-Clause License.

"""Test Moller-Plesset logfiles in cclib"""

from cclib.parser import utils

import numpy


class GenericMP2Test:
    """Generic MP2 unittest"""

    level = 2

    def testsizeandshape(self, data) -> None:
        """(MP2) Are the dimensions of mpenergies correct?"""
        assert data.mpenergies.shape == (len(data.scfenergies), self.level - 1)

    def testsign(self, data) -> None:
        """Are the Moller-Plesset corrections negative?"""
        if self.level == 2:
            corrections = data.mpenergies[:, 0] - data.scfenergies
        else:
            corrections = data.mpenergies[:, self.level - 2] - data.mpenergies[:, self.level - 3]
        assert numpy.all(corrections < 0.0)

    def testmp2total(self, data: "ccData") -> None:
        """Is the MP2 energy a total energy, below the SCF energy, at every level?"""
        assert numpy.all(data.mpenergies[:, 0] - data.scfenergies < 0.0)


class GenericMP3Test(GenericMP2Test):
    """Generic MP3 unittest"""

    level = 3


class GenericMP4SDQTest(GenericMP2Test):
    """Generic MP4(SDQ) unittest"""

    level = 4


class GenericMP4SDTQTest(GenericMP2Test):
    """Generic MP4(SDTQ) unittest"""

    level = 4


class GenericMP5Test(GenericMP2Test):
    """Generic MP5 unittest"""

    level = 5


class GaussianMP2Test(GenericMP2Test):
    """Customized MP2 unittest"""

    def testnocoeffs(self, data) -> None:
        """Are natural orbital coefficients the right size?"""
        assert data.nocoeffs.shape == (data.nmo, data.nbasis)

    def testnooccnos(self, data) -> None:
        """Are natural orbital occupation numbers the right size?"""
        assert data.nooccnos.shape == (data.nmo,)


class GaussianMP3Test(GenericMP2Test):
    """Customized MP3 unittest"""

    level = 3


class GaussianMP4SDQTest(GenericMP2Test):
    """Customized MP4-SDQ unittest"""

    level = 4


class GaussianMP4SDTQTest(GenericMP2Test):
    """Customized MP4-SDTQ unittest"""

    level = 4


class GaussianMP5Test(GenericMP5Test):
    """Customized MP5 unittest (unrestricted reference)"""

    def testmethods(self, data) -> None:
        """Is the unrestricted reference Hartree-Fock, not DFT?"""
        assert data.metadata["methods"] == ["HF", "MP2", "MP3", "MP4", "MP5"]
        assert "functional" not in data.metadata


class QChemMP4SDQTest(GenericMP2Test):
    """Customized MP4-SDQ unittest"""

    level = 4


class QChemMP4SDTQTest(GenericMP2Test):
    """Customized MP4-SD(T)Q unittest"""

    level = 5


class GenericDoubleHybridTest:
    """Generic double-hybrid DFT unittest"""

    # Total energy (hartree) printed by the program, dispersion correction included
    total_energy = None

    def testsizeandshape(self, data: "ccData") -> None:
        """(Double hybrid) Is there one MP2 energy per SCF energy?"""
        assert data.mpenergies.shape == (len(data.scfenergies), 1)

    def testsign(self, data: "ccData") -> None:
        """Is the MP2-like correlation of the double hybrid negative?"""
        assert numpy.all(data.mpenergies[:, 0] - data.scfenergies < 0.0)

    def testtotalenergy(self, data: "ccData") -> None:
        """Is the total energy the one printed by the program, dispersion included?"""
        assert abs(
            data.mpenergies[-1, 0] - utils.convertor(self.total_energy, "hartree", "eV")
        ) < utils.convertor(1.0e-8, "hartree", "eV")


class GaussianDoubleHybridTest(GenericDoubleHybridTest):
    """Customized double-hybrid DFT unittest"""

    # Gaussian 09, B2PLYP-D3(BJ): "E(B2PLYP) =" line
    total_energy = -75.215693622163


class OrcaDoubleHybridTest(GenericDoubleHybridTest):
    """Customized double-hybrid DFT unittest"""

    # ORCA 6.1, B2PLYP-D3(BJ): "FINAL SINGLE POINT ENERGY", which includes the
    # dispersion correction, unlike "MP2 TOTAL ENERGY"
    total_energy = -75.212306493028
