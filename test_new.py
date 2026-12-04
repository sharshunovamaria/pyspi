import time
from datetime import datetime

import astropy.units as u
import numpy as np
from astromodels import (
    Log_uniform_prior,
    Model,
    PointSource,
    Powerlaw,
    Uniform_prior,
)
from astropy.coordinates import SkyCoord
from astropy.time import Time
from mpi4py import MPI
from threeML import (
    BayesianAnalysis,
    DataList,
    display_spectrum_model_counts,
    plot_spectra,
)

from pyspi.clustering.pointing import PointingClusters
from pyspi.utils.dispersionspectrumsetlike import DispersionSpectrumSetLike
from pyspi.utils.query import SelectData

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

target = SkyCoord.from_name("Crab")
pulsar = SkyCoord.from_name("1A0535+262")
sd = SelectData(target)
start = datetime(2003, 1, 1)
stop = datetime(2003, 3, 31)


sd.filter(
    time_range=(Time(start).mjd, Time(stop).mjd),
    min_good_spi=1000,
    radius=10 * u.deg,
    scw_id_range=(43 * 1e8, 44 * 1e8),
)
sd.table = sd.table[:8]

time.sleep(rank * 5)
pc = PointingClusters(
    sd,
    cluster_size_range=(4, 4),  # , cluster_size_preference_threshold=(2.0, 2.0, 2.0)
)
if rank == 0:
    print(len(pc.cluster_list), flush=True)
    pc.get_cluster_infos()

data = []
cluster_list = pc.cluster_list
for c in range(len(cluster_list)):
    dsp = DispersionSpectrumSetLike.from_pointing_list(
        str(cluster_list[c]),
        cluster_list[c],
        np.geomspace(20, 600, 41),
        np.geomspace(10, 1000, 500),
        pointing_pos=[target.ra.deg, target.dec.deg],
    )
    data.append(dsp)

# model the crab
pl = Powerlaw()
ps = PointSource("crab", ra=target.ra.deg, dec=target.dec.deg, spectral_shape=pl)

# model a the pulsar
pl2 = Powerlaw()
psr = PointSource("pulsar", ra=pulsar.ra.deg, dec=pulsar.dec.deg, spectral_shape=pl2)

model = Model(*[ps, psr])
pl.piv.value = 100

# use a bit lower reference value
pl2.piv.value = 30

dsp.set_model(model)

pl.index.set_uninformative_prior(Uniform_prior)
pl.K.set_uninformative_prior(Log_uniform_prior)


pl2.K.max_value = 1e-1  # constrain the max value of the pulsar normalization a bit
pl2.index.max_value = -0.1  # constrain the max value of the pulsar index a bit

pl2.index.set_uninformative_prior(Uniform_prior)
pl2.K.set_uninformative_prior(Log_uniform_prior)


ba = BayesianAnalysis(model, DataList(*data))
ba.set_sampler("ultranest")
ba.sampler.setup()
comm.Barrier()
ba.sample()
if rank == 0:
    print(ba.results)
    fig = ba.results.corner_plot()
    fig.savefig("test_corner.png")
    print(
        ba.results.get_flux(
            ene_min=50 * u.keV, ene_max=100 * u.keV, flux_unit="cm-2 s-1"
        )
    )
    fig = display_spectrum_model_counts(ba)
    fig.savefig("test_counts.png")
    fig = plot_spectra(ba.results)
    fig.savefig("test_spectrum.png")
