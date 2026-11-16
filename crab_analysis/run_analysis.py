import sys
sys.path.insert(0, '.')

import yaml
import numpy as np
import pickle
import os
import gc
import shutil
import astromodels as am
from astromodels import Model, PointSource, Log_uniform_prior, Uniform_prior
from MultinestClusterFit import MultinestClusterFit, extract_pointing_info
from PointingClusters import PointingClusters
import re



CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)



BATCH_SIZE = config.get('fitting', {}).get('batch_size')
MAX_CLUSTERS = config.get('fitting', {}).get('max_clusters')




#Clustering!
CLUSTER_FILE = "clusters.pickle"


if not os.path.exists(CLUSTER_FILE):
    print("=== Running Full Sophisticated Clustering Algorithm ===")
    print("This may take some time for large datasets...")

    pc = PointingClusters(
        orbit_paths=[config['data']['base_dir']],
        min_angle_dif=0.5,
        max_angle_dif=15.0,
        max_time_dif=0.5,
        radius_around_source=8.0,
        min_time_elapsed=300.0,
        cluster_size_range=(2, 4),
        center_ra=(config['sources'][0]['ra'] if config.get('sources')
                   else config['rightascension']['default']),
        center_dec=(config['sources'][0]['dec'] if config.get('sources')
                    else config['declination']['default']),
    )
    pointings = pc.pointings


    with open(CLUSTER_FILE, "wb") as f:
        pickle.dump(pointings, f)
    print(f"Saved {len(pointings)} clusters to {CLUSTER_FILE}")
else:
    print(f"Loading precomputed clusters from {CLUSTER_FILE}")
    with open(CLUSTER_FILE, "rb") as f:
        pointings = pickle.load(f)


print(f"Using {len(pointings)} clusters")
print("Cluster sizes:", [len(c) for c in pointings])



#Drop cluster with no useble data!

usable_pointings = []
skipped = []
skipped_livetime = []
for cluster in pointings:
    total_counts = 0.0
    has_zero_livetime_pointing = False
    for p_id, path in cluster:
        try:
            _, time_elapsed, _, counts_f = extract_pointing_info(path, p_id)
            total_counts += counts_f.sum()
            if np.all(np.asarray(time_elapsed) <= 0):
                has_zero_livetime_pointing = True
        except Exception as e:
            print(f"WARNING!! could not read {p_id}: {e}")
    if has_zero_livetime_pointing:
        skipped_livetime.append([p_id for p_id, _ in cluster])
    elif total_counts > 0:
        usable_pointings.append(cluster)
    else:
        skipped.append([p_id for p_id, _ in cluster])


if skipped:
    print(f"\nSkipping {len(skipped)} clusters with zero usable counts, no calibrated event data found for any pointing in them:")
    for ids in skipped:
        print(f" {ids}")


if skipped_livetime:
    print(f"\nSkipping {len(skipped_livetime)} clusters containing a pointing with zero real exposure on every detector")
    for ids in skipped_livetime:
        print(f" {ids}")



pointings = tuple(usable_pointings)


ONLY_SIZE = config.get('fitting', {}).get('only_size')
if ONLY_SIZE is not None:
    pointings = tuple(c for c in pointings if len(c) == int(ONLY_SIZE))
    print(f"\nonly_size={ONLY_SIZE}: {len(pointings)} usable clusters of that size kept")




ONLY_REV = config.get('fitting', {}).get('only_revolution')
if ONLY_REV is not None:
    _revs = {str(r).zfill(4) for r in (ONLY_REV if isinstance(ONLY_REV, (list, tuple)) else [ONLY_REV])}
    pointings = tuple(c for c in pointings if all(str(p_id)[:4] in _revs for p_id, _ in c))
    print(f"\nonly_revolution={sorted(_revs)}: {len(pointings)} usable clusters kept")

if MAX_CLUSTERS is not None and MAX_CLUSTERS < len(pointings):
    print(f"\n=== max_clusters={MAX_CLUSTERS} set: using only the first {MAX_CLUSTERS} of {len(pointings)} usable clusters")
    pointings = pointings[:MAX_CLUSTERS]
    #not final result


if len(pointings) == 0:
    raise RuntimeError(
        "No cluster has any usable calibrated count data" )

print(f"\nProceeding with {len(pointings)} usable cluster(s)")




DEFAULT_PRIORS = {
    'Band': {'K': ('log', 1e-8, 1.0), 'xp': ('log', 30.0, 300.0),
             'alpha': ('uniform', -1.9, -0.3), 'beta': ('uniform', -4.0, -2.0)},
    'Powerlaw': {'K': ('log', 1e-8, 1.0), 'index': ('uniform', -4.0, -1.0)},
    'Cutoff_powerlaw': {'K': ('log', 1e-8, 1.0), 'index': ('uniform', -3.0, 0.0),
                        'xc': ('log', 20.0, 1000.0)},
}
#alphas lower bound for Band must stay above -2. the break energy (alpha-beta)*xp/(2+alpha) is singular at alpha=-2 and complex/NaN below it



def _legacy_sources(cfg):
    ra_cfg, dec_cfg = cfg['rightascension'], cfg['declination']
    s = {'name': cfg['source']['name'], 'ra': ra_cfg['default'], 'dec': dec_cfg['default'],
         'model': cfg['model']['default'],
         'parameters': {k: v for k, v in cfg['model'].items() if k != 'default'}}
    if ra_cfg.get('ramin') is not None and ra_cfg.get('ramax') is not None:
        s['ra_bounds'] = [ra_cfg['ramin'], ra_cfg['ramax']]
    if dec_cfg.get('decmin') is not None and dec_cfg.get('decmax') is not None:
        s['dec_bounds'] = [dec_cfg['decmin'], dec_cfg['decmax']]
    return [s]



def _make_prior(kind, lo, hi):
    kind = str(kind).lower()
    if kind in ('log', 'loguniform', 'log_uniform'):
        return Log_uniform_prior(lower_bound=lo, upper_bound=hi)
    if kind in ('uniform', 'uni', 'linear'):
        return Uniform_prior(lower_bound=lo, upper_bound=hi)
    raise ValueError(f"unknown prior kind '{kind}' (use 'log' or 'uniform')")



def _build_source(sc):
    #Returns PointSource, model_name, safe_name

    safe_name = re.sub(r'\W', '_', str(sc['name']))
    if safe_name != str(sc['name']):
        print(f" NOTE! source name '{sc['name']}' is not a valid identifier. used '{safe_name}'")
    model_name = sc['model']
    try:
        spectrum = getattr(am, model_name)()
    except AttributeError:
        raise ValueError(f"'{model_name}' is not a known astromodels function class "
                         f"(source '{safe_name}'). Check the spelling (case-sensitive).")


    user_params = sc.get('parameters') or {}
    for key, value in user_params.items():
        if key in spectrum.parameters:
            spectrum.parameters[key].value = float(value)
        else:
            print(f" NOTE! [{safe_name}] key '{key}' is not a parameter of {model_name} "
                  f"({list(spectrum.parameters.keys())}); ignored.")
    if 'piv' in spectrum.parameters and 'piv' not in user_params:
        spectrum.parameters['piv'].value = 100.0
    if 'piv' in spectrum.parameters:
        spectrum.parameters['piv'].fix = True

    user_priors = sc.get('priors') or {}
    defaults = DEFAULT_PRIORS.get(model_name, {})
    for pname, par in spectrum.parameters.items():
        if not par.free:
            continue
        spec = user_priors.get(pname) or defaults.get(pname)
        if spec is None:
            lo, hi = par.bounds
            if lo is None or hi is None:
                raise ValueError(f"[{safe_name}] free parameter '{pname}' of {model_name} has no "
                                 f"prior or bounds; add  priors: {{{pname}: [log|uniform, low, high]}}")
            spec = ('log' if lo > 0 else 'uniform', lo, hi)
            print(f" NOTE! [{safe_name}] auto-assigned prior for {pname}, bounds=({lo}, {hi}) "
                  f"override with 'priors' in the config if this isn't right")
            
        kind, lo, hi = spec
        lo, hi = float(lo), float(hi)
        par.value = min(max(float(par.value), lo), hi)
        par.bounds = (lo, hi)
        par.prior = _make_prior(kind, lo, hi)



    src = PointSource(safe_name, ra=float(sc['ra']), dec=float(sc['dec']), spectral_shape=spectrum)
    for coord, key in (('ra', 'ra_bounds'), ('dec', 'dec_bounds')):
        b = sc.get(key)
        if b:
            p = getattr(src.position, coord)
            p.free = True
            p.bounds = (float(b[0]), float(b[1]))
            p.prior = Uniform_prior(lower_bound=float(b[0]), upper_bound=float(b[1]))
            print(f"  [{safe_name}] {coord} is a free parameter, bounds=({b[0]}, {b[1]})")
    return src, model_name, safe_name

SOURCES_CFG = config.get('sources') or _legacy_sources(config)
_built = [_build_source(sc) for sc in SOURCES_CFG]
if len({b[2] for b in _built}) != len(_built):
    raise ValueError("source names must be unique")
SOURCE_INFO = [(safe, mname) for _, mname, safe in _built]     #[(name, model_name)]
model_name = SOURCE_INFO[0][1]                                   
model = Model(*[b[0] for b in _built])
print("\nSources in this fit: " + ", ".join(f"{n} ({m})" for n, m in SOURCE_INFO))
print("Free parameters: " + ", ".join(model.free_parameters.keys()))




#Fitting
REBIN_CFG = config.get('fitting', {}).get('rebin')


def simple_binning(energy_bins, counts, energy_range=None):
    if not REBIN_CFG:
        return energy_bins, counts
    lo, hi = float(REBIN_CFG['emin']), float(REBIN_CFG['emax'])
    factor = int(REBIN_CFG.get('factor', 1))
    edges = np.asarray(energy_bins, dtype=float)
    tol = 1e-3
    i0 = int(np.argmax(edges >= lo - tol))                  #first edge >= lo
    i1 = int(len(edges) - 1 - np.argmax(edges[::-1] <= hi + tol))  #last edge <= hi
    n_native = i1 - i0
    n_groups = n_native // factor
    if n_groups < 1:
        raise ValueError(f"rebin: no bins left for [{lo}, {hi}] factor {factor}")
    i1_used = i0 + n_groups * factor


    new_edges = edges[i0:i1_used + 1:factor]
    sel = np.asarray(counts)[:, i0:i1_used]
    new_counts = sel.reshape(sel.shape[0], n_groups, factor).sum(axis=2)


    if not getattr(simple_binning, "_printed", False):
        print(f"[rebin] {n_native} native bins in [{lo}, {hi}] keV -> "
              f"{n_groups} bins (factor {factor}, edges "
              f"{new_edges[0]:.2f}-{new_edges[-1]:.2f} keV)")
        simple_binning._printed = True
    return new_edges, new_counts



energyrange_cfg = config['energyrange']
energy_range = tuple(energyrange_cfg['default'])
n_channels = config['fitting'].get('n_channels', 25)
emod = np.geomspace(energyrange_cfg['emin'], energyrange_cfg['emax'], n_channels + 1)
n_live_points = config['fitting'].get('n_live_points', 800)
base_folder = config['output']['folder']






_KEV_TO_ERG = 1.602176634e-9
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _band_n(E, K, a, xp, b, piv=100.0):
    E = np.asarray(E, dtype=float)[None, :]
    K, a, xp, b = (np.asarray(v, dtype=float)[:, None] for v in (K, a, xp, b))
    Ec = (a - b) * xp / (2 + a)
    low = K * (E / piv) ** a * np.exp(-(2 + a) * E / xp)
    high = K * ((a - b) * xp / ((2 + a) * piv)) ** (a - b) * np.exp(b - a) * (E / piv) ** b
    return np.where(E < Ec, low, high)



def _pct(x):
    lo, med, hi = np.percentile(x, [16, 50, 84])
    return float(med), float(med - lo), float(hi - med)


def _quantities_from_density(dens):
    Eg = np.geomspace(30, 500, 400)
    h = 0.01
    pts = (40.0, 100.0, 300.0)
    E_all = np.concatenate([np.array(pts),
                            np.array([[E * (1 - h), E * (1 + h)] for E in pts]).ravel(), Eg])
    n = dens(E_all)
    out = {}
    out["N(100keV) [ph/cm2/s/keV]"] = _pct(n[:, 1])
    out["N(40keV)"] = _pct(n[:, 0])
    out["N(300keV)"] = _pct(n[:, 2])
    for k, E in enumerate(pts):
        f1, f2 = n[:, 3 + 2 * k], n[:, 4 + 2 * k]
        out[f"photon index @{E:.0f}keV"] = _pct(np.log(f2 / f1) / np.log((1 + h) / (1 - h)))
    ng = n[:, 9:]
    out["energy flux 30-500keV [erg/cm2/s]"] = _pct(_trapz(ng * Eg[None, :] ** 2, np.log(Eg), axis=1) * _KEV_TO_ERG)
    return out


def _derived_from_chain(chain_file):
    d = np.loadtxt(chain_file)
    keys = list(model.free_parameters.keys())          
    result = {}
    for (sname, mname), (src, _, _) in zip(SOURCE_INFO, _built):
        cols = {k.split('.')[-1]: i for i, k in enumerate(keys)
                if k.split('.')[0] == sname and '.spectrum.' in k}
        sp = src.spectrum.main.shape
        piv = float(sp.piv.value) if 'piv' in sp.parameters else 100.0
        if mname == 'Band':
            dens = lambda E, c=cols, piv=piv: _band_n(E, d[:, c['K']], d[:, c['alpha']],
                                                      d[:, c['xp']], d[:, c['beta']], piv)
        else:
            idx = np.linspace(0, len(d) - 1, min(len(d), 1500)).astype(int)
            def dens(E, sp=sp, c=cols, idx=idx):
                res = np.empty((len(idx), len(E)))
                for r, i in enumerate(idx):
                    for p, col in c.items():
                        sp.parameters[p].value = d[i, col]
                    res[r] = sp(E)
                return res
        result[sname] = _quantities_from_density(dens)
    return result

def _print_derived(derived, indent="    "):
    #First source: 'DERIVED <name>: ...' (parsed by the sweep scripts, unchanged). Other sources: 'DERIVED[<source>] <name>: ...'
    for si, (sname, dd) in enumerate(derived.items()):
        tag = "DERIVED" if si == 0 else f"DERIVED[{sname}]"
        for k, (m, lo, hi) in dd.items():
            print(f"{indent}{tag} {k}: {m:.5g} -{lo:.2g} +{hi:.2g}")


            
def _run_one_fit(batch_pointings, folder):
    #Runs one full MultinestClusterFit and returns fit, param_summary_dict, derived


    os.makedirs(folder, exist_ok=True)
    fit = MultinestClusterFit(
        pointings=batch_pointings,
        source_model=model,
        energy_range=energy_range,
        emod=emod,
        binning_func=simple_binning,
        folder=folder,
        n_live_points=n_live_points,
    )

    try:
        fit.parameter_fit_distribution()
    except Exception as e:
        print(f"  NOTE: could not save corner plot for {folder}: {e}")

    if os.path.isdir("./chains"):
        dest = os.path.join(folder, "chains")
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.move("./chains", dest)
    summary = {
        col: (fit._dff[col].mean(), fit._dff[col].std())
        for col in fit._dff.columns
    }
    derived = None
    try:
        derived = _derived_from_chain(os.path.join(folder, "chains", "1-post_equal_weights.dat"))
    except Exception as e:
        print(f"Could not compute derived quantities for {folder}: {e}")
    return fit, summary, derived


MAX_OFFAXIS = config.get('fitting', {}).get('max_offaxis_deg')
if MAX_OFFAXIS is not None:
    from pyspi.utils.function_utils import find_needed_ids
    from pyspi.utils.response.spi_pointing import SPIPointing
    from pyspi.utils.response.spi_frame import transform_icrs_to_spi
    from pyspi.io.package_data import get_path_of_external_data_dir
    _pdir = os.path.join(get_path_of_external_data_dir(), 'pointing_data')
    _tra, _tdec = SOURCES_CFG[0]['ra'], SOURCES_CFG[0]['dec']


    def _offaxis_deg(p_id, path):
        try:
            ts = extract_pointing_info(path, p_id)[0]
            m3 = np.array(SPIPointing(os.path.join(_pdir, find_needed_ids(ts),
                                                   'sc_orbit_param.fits.gz')).sc_matrix[10])
            lon, lat = transform_icrs_to_spi(_tra, _tdec, m3)
            c = np.cos(np.radians(lat)) * np.cos(np.radians(lon))
            return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        except Exception:
            return float('inf')          #if no usable geometry -> treated as off-axis

        

    _kept, _dropped = [], []
    for cluster in pointings:
        angles = [_offaxis_deg(p_id, path) for p_id, path in cluster]
        (_kept if max(angles) <= float(MAX_OFFAXIS) else _dropped).append((cluster, max(angles)))
    pointings = tuple(c for c, _ in _kept)
    print(f"\n=== max_offaxis_deg={MAX_OFFAXIS}: {len(_kept)} cluster(s) kept, "
          f"{len(_dropped)} dropped (target further off-axis than that in some pointing) ===")
    for c, a in _dropped:
        print(f"    dropped {[str(p) for p, _ in c]}: max off-axis angle {a:.1f} deg")
    if not pointings:
        print("No cluster left after the off-axis cut -- nothing to fit.")
        sys.exit(0)


all_summaries = []
all_derived = []



# Group clusters by size first
from collections import OrderedDict
by_size = OrderedDict()
for cluster in pointings:
    by_size.setdefault(len(cluster), []).append(cluster)

print(f"\nCluster sizes present: "
      f"{ {size: len(cl) for size, cl in by_size.items()} }, fitting each size group separately") #required for numba



batch_index = 0
for size, clusters_of_this_size in by_size.items():
    if BATCH_SIZE is None or BATCH_SIZE >= len(clusters_of_this_size):
        groups = [clusters_of_this_size]
    else:
        n_sub = (len(clusters_of_this_size) + BATCH_SIZE - 1) // BATCH_SIZE
        groups = [clusters_of_this_size[i*BATCH_SIZE:(i+1)*BATCH_SIZE] for i in range(n_sub)]

    for group in groups:
        batch_folder = f"{base_folder}_size{size}_batch{batch_index}"
        print(f"\nsize-{size} batch (clusters: {len(group)}) -> {batch_folder}")


        fit, summary, derived = _run_one_fit(group, batch_folder)
        all_summaries.append((f"size{size}_batch{batch_index}", summary))
        if derived:
            all_derived.append((f"size{size}_batch{batch_index}", len(group), derived))
            print(f"\n Derived quantities (median -lo +hi), size-{size} batch, {len(group)} clusters:")
            _print_derived(derived)
        batch_index += 1

        #memory-saving step: drop everything this batch was holding (like response matrices, chain arrays, the ChainConsumer object) before starting the next batch
        del fit
        gc.collect()



print("\nCross-batch parameter agreement (mean +/- std)")
param_names = list(all_summaries[0][1].keys())
for pname in param_names:
    print(f"\n{pname}:")
    for label, summary in all_summaries:
        mean, std = summary[pname]
        print(f"    {label}: {mean:.5g} +/- {std:.5g}")
print(
    "\nIf these ranges don't overlap across batches, something differs between batches"
    )



print("\nDerived quantities per batch")
for label, n_cl, derived in all_derived:
    print(f"  {label} ({n_cl} clusters):")
    for si, (sname, dd) in enumerate(derived.items()):
        if len(derived) > 1:
            print(f"   [{sname}]")
        for k, (m, lo, hi) in dd.items():
            print(f"    {k}: {m:.5g} -{lo:.2g} +{hi:.2g}")

            

print("\nAnalysis finished!")