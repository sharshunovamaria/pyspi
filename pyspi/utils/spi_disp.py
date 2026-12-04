import logging

import numpy as np
from threeML import DispersionSpectrumLike
from threeML.utils.spectrum.binned_spectrum import BinnedSpectrumWithDispersion

from pyspi.utils.data_builder.science_window import SPIPointingSpectrum
from pyspi.utils.function_utils import find_response_version
from pyspi.utils.response.spi_drm import SPIDRM
from pyspi.utils.response.spi_response import ResponseRMFGenerator
from pyspi.utils.rsp_bases import get_base_rsp

log = logging.getLogger(__name__)


class SPIPointingPlugin(DispersionSpectrumLike):
    def __init__(
        self,
        name,
        data,
        background=None,
        verbose=True,
        **kwargs,
    ):
        self._positions = None
        self._free_positions = None

        assert isinstance(data.response, SPIDRM), "Response is not a SPI response"
        super().__init__(name, data, background, verbose, **kwargs)

    def set_model(self, likelihoodModel):
        assert len(likelihoodModel.extended_sources) == 0, (
            "Can not use extended sources with pyspi yet"
        )

        super().set_model(likelihoodModel)
        self._free_positions = np.zeros(len(self._like_model.point_sources), dtype=bool)
        for i, key in enumerate(self._like_model.point_sources):
            if (
                self._like_model.point_sources[key].position.ra.free
                or self._like_model.point_sources[key].position.dec.free
            ):
                self._free_positions[i] = True

        self._drm_cache = {i: None for i in np.flatnonzero(~self._free_positions)}

    def get_log_like(self):
        raise RuntimeError("You must not use singular SPI pointings")

    @property
    def positions(self):
        return self._positions

    @positions.setter
    def positions(self, positions):
        self._positions = positions

    def get_model(self, precalc_fluxes=None):
        model = (
            self._evaluate_model(precalc_fluxes=precalc_fluxes)
            * self._observed_spectrum.exposure
        )
        return self._nuisance_parameter.value * model

    def _evaluate_model(self, precalc_fluxes=None):
        if precalc_fluxes is None:
            precalc_fluxes = self._integral_flux()
        assert precalc_fluxes is not None

        if 0 in self._drm_cache:
            if self._drm_cache[0] is None:
                self._response.set_location(*self.positions[0])
                self._drm_cache[0] = self._response.matrix.copy()
            else:
                self._response.replace_matrix(self._drm_cache[0])

        else:
            self._response.set_location(*self.positions[0])
        res = self._response.convolve(precalc_fluxes=precalc_fluxes[0])

        for i in range(len(precalc_fluxes) - 1):
            if i + 1 in self._drm_cache:
                if self._drm_cache[i + 1] is None:
                    self._response.set_location(*self.positions[i + 1])
                    self._drm_cache[i + 1] = self._response.matrix.copy()
                else:
                    self._response.replace_matrix(self._drm_cache[i + 1])
            else:
                self._response.set_location(*self.positions[i + 1])
            res += self._response.convolve(precalc_fluxes=precalc_fluxes[i + 1])
        return res

    def rebin_on_source(self, *args, **kwargs):
        raise NotImplementedError(
            "This function can not be called on singular SPI plugins - use the set"
        )

    def rebin_on_background(self, *args, **kwargs):
        raise NotImplementedError(
            "This function can not be called on singular SPI plugins - use the set"
        )

    @classmethod
    def from_pointing_number(cls, pointing_number, det, energy_bins, mc_energies):
        # TODO: this only works for singles currently
        spectrum = SPIPointingSpectrum(pointing_number, energy_bins)
        return cls.from_data(
            spectrum.time_start,
            spectrum.livetimes[det],
            spectrum.counts[det],
            spectrum.ebounds,
            mc_energies,
            pointing_number,
            det,
        )

    @classmethod
    def from_data(
        cls,
        time_start,
        time_elapsed,
        counts,
        energy_bins,
        mc_energies,
        pointing_number,
        det,
        pointing_pos=None,
    ):
        version = find_response_version(time_start)
        rsp_base = get_base_rsp(version)
        rsp_gen = ResponseRMFGenerator.from_time(
            time_start, det, energy_bins, mc_energies, rsp_base
        )
        if pointing_pos is None:
            rsp = SPIDRM(rsp_gen, 0, 0)
        else:
            rsp = SPIDRM(rsp_gen, pointing_pos[0], pointing_pos[1])

        bsp = BinnedSpectrumWithDispersion(
            counts=counts,
            exposure=time_elapsed,
            response=rsp,
            is_poisson=True,
            mission="INTEGRAL",
            instrument=f"SPI{det}",
            # tstart=datetime.strptime(time_start, "%y%m%d %H%M%S"),
        )
        return cls(name=f"SPIID{pointing_number}det{det}", data=bsp)

    def _differential_flux(self, energies, likelihood_model=None):
        # will have to temp fix this while not available in 3ML

        if likelihood_model is None:
            likelihood_model = self._like_model
        if self._source_name is None:
            if not hasattr(self, "_n_sources"):
                self._n_sources = likelihood_model.get_number_of_point_sources()
            if not hasattr(self, "_positions"):
                self._positions = np.empty((self._n_sources, 2), dtype=float)

            fluxes = np.empty((self._n_sources, len(energies)), dtype=float)

            for i in range(self._n_sources):
                fluxes[i] = likelihood_model.get_point_source_fluxes(
                    i, energies, tag=self._tag, stokes=self._stokes
                )
                self._positions[i] = np.array(
                    likelihood_model.get_point_source_position(i)
                )

            return fluxes

        else:
            if not hasattr(self, "_n_sources"):
                self._n_sources = 1

            fluxes = np.empty((1, len(energies)), dtype=float)
            if not hasattr(self, "_positions"):
                self._positions = np.empty((self._n_sources, 2), dtype=float)

            fluxes[0] = likelihood_model.sources[self._source_name](
                energies, tag=self._tag, stokes=self._stokes
            )
            self._positions[0] = np.array(likelihood_model.get_point_source_position(0))

            return fluxes

    def _integral_flux(self, *args, **kwargs):

        method = self._model_integrate_method

        if self._has_contiguous_energies:
            e_edges = np.asarray(self._predefined_energies)
            e_lo = e_edges[:-1]
            e_hi = e_edges[1:]
        else:
            e_lo = np.asarray(args[0])
            e_hi = np.asarray(args[1])

        widths = e_hi - e_lo

        if method == "riemann":
            e_mid = 0.5 * (e_lo + e_hi)
            return self._differential_flux(e_mid) * widths

        elif method in ("trapz", "simpson"):
            if self._has_contiguous_energies:
                fluxes = self._differential_flux(e_edges)
                f_lo = fluxes[..., :-1]
                f_hi = fluxes[..., 1:]
            else:
                f_lo = self._differential_flux(e_lo)
                f_hi = self._differential_flux(e_hi)

            if method == "trapz":
                return 0.5 * (f_lo + f_hi) * widths

            elif method == "simpson":
                e_mid = 0.5 * (e_lo + e_hi)
                f_mid = self._differential_flux(e_mid)

                return (f_lo + 4.0 * f_mid + f_hi) * widths / 6.0

        else:
            raise ValueError(f"Unknown integration method: {method}")

    @property
    def integral_flux(self):
        return self._integral_flux
