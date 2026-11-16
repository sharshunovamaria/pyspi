from astropy.coordinates import SkyCoord
import numpy as np
from IntegralQuery import SearchQuery, IntegralQuery, Filter, Range
from IntegralPointingClustering import ClusteredQuery
import astropy.io.fits as fits
from astropy.table import Table
from datetime import datetime
from pyspi.utils.function_utils import find_response_version
from pyspi.utils.response.spi_response import ResponseRMFGenerator
from pyspi.utils.livedets import get_live_dets
import os
import re
import shutil
import socket
import contextlib
import astropy.time as at
import pickle

from rsp_bases import rsp_bases


class BlockedNetworkAccess(Exception):
    """Raised instead of letting PySPI fall back to ISDC over the network."""
    pass


@contextlib.contextmanager
def no_network():
    """
    Temporarily disable outbound network access so PySPI's get_files()
    fallback (AFS, then ftp/rsync to isdcarc.unige.ch) fails instantly
    instead of hanging on a network timeout. See earlier versions of
    this file for the full explanation.
    """
    original_connect = socket.socket.connect
    original_system = os.system

    def _blocked_connect(self, *args, **kwargs):
        raise BlockedNetworkAccess("Outbound network access is disabled during local-only PySPI scan")

    def _blocked_system(cmd):
        if "rsync" in cmd or "isdcarc" in cmd:
            raise BlockedNetworkAccess(f"Blocked network fallback command: {cmd}")
        return original_system(cmd)

    socket.socket.connect = _blocked_connect
    os.system = _blocked_system
    try:
        yield
    finally:
        socket.socket.connect = original_connect
        os.system = original_system


# Set True ONLY for quick smoke tests, never for a science result: see the
# comment at the substitution call in _get_scw_ids.
ALLOW_GEOMETRY_SUBSTITUTION = False

# The 4 files PySPI's own get_files() looks for before it falls back to
# AFS / ISDC FTP.
_PYSPI_NEEDED_EXTENSIONS = [
    "sc_orbit_param.fits.gz",
    "spi_oper.fits.gz",
    "spi_science_hk.fits.gz",
    "spi_gti.fits.gz",
]


def _ensure_pyspi_cache(scw_dir, pointing_id):
    """
    Make sure PySPI's own external-data cache has the files it needs for
    this pointing, symlinking them in from our local scw_dir if we
    already have them. Returns True if the cache is ready, False if any
    needed file is missing on disk locally (caller should skip -- this
    never touches the network).
    """
    from pyspi.io.package_data import get_path_of_external_data_dir

    cache_dir = os.path.join(
        get_path_of_external_data_dir(), "pointing_data", pointing_id
    )
    os.makedirs(cache_dir, exist_ok=True)

    for ext in _PYSPI_NEEDED_EXTENSIONS:
        dst = os.path.join(cache_dir, ext)
        if os.path.exists(dst):
            continue
        src = os.path.join(scw_dir, ext)
        if not os.path.exists(src):
            return False
        os.symlink(src, dst)

    return True


def _try_substitute_nearby_geometry(exc_message):
    """
    PySPI needs ALL 4 files (sc_orbit_param, spi_oper, spi_science_hk,
    spi_gti -- see _PYSPI_NEEDED_EXTENSIONS) to be present locally for a
    given pointing_id before it will build a response matrix for it --
    not just the geometry file. If PySPI's error message reveals which
    exact pointing_id it wanted (regardless of WHICH of the 4 files
    triggered the error first), look for another pointing_id from the
    SAME revolution that already has the COMPLETE local bundle cached,
    and copy every needed file over as an approximation.

    This is an explicit, loudly-logged APPROXIMATION -- kept here as a
    safety net, but shouldn't be needed at all for data where we already
    have the exact real scw's own full file set (as with new_data/scw).
    """
    from pyspi.io.package_data import get_path_of_external_data_dir

    m = re.search(r'scw/(\d{4})/(\d{12})\.001/\w+\.fits\.gz', exc_message)
    if not m:
        return None
    rev, wanted_id = m.group(1), m.group(2)

    cache_root = os.path.join(get_path_of_external_data_dir(), "pointing_data")
    if not os.path.isdir(cache_root):
        return None

    target_dir = os.path.join(cache_root, wanted_id)

    for candidate in sorted(os.listdir(cache_root)):
        if not candidate.startswith(rev) or candidate == wanted_id:
            continue
        candidate_dir = os.path.join(cache_root, candidate)

        # Only use this candidate if it has the COMPLETE set of 4 files,
        # all non-empty -- a partial bundle would just move the failure
        # to whichever file is still missing.
        if not all(
            os.path.exists(os.path.join(candidate_dir, ext))
            and os.path.getsize(os.path.join(candidate_dir, ext)) > 0
            for ext in _PYSPI_NEEDED_EXTENSIONS
        ):
            continue

        os.makedirs(target_dir, exist_ok=True)
        for ext in _PYSPI_NEEDED_EXTENSIONS:
            src = os.path.join(candidate_dir, ext)
            dst = os.path.join(target_dir, ext)
            if not os.path.exists(dst) or os.path.getsize(dst) == 0:
                if os.path.lexists(dst):
                    os.remove(dst)  # clear a zero-byte/broken leftover first
                # Use a symlink rather than copying the file's bytes.
                # PySPI only ever READS these cached files, so a symlink
                # is functionally identical to a real copy -- but costs
                # ~0 disk space instead of duplicating the same handful
                # of files into a new directory for every single
                # substituted pointing (which is what filled the disk
                # and produced "OSError: [Errno 5] Input/output error"
                # mid-run). Falls back to an actual byte copy only if
                # symlinks aren't permitted on this filesystem/mount.
                try:
                    os.symlink(src, dst)
                except OSError:
                    with open(src, 'rb') as _fsrc, open(dst, 'wb') as _fdst:
                        shutil.copyfileobj(_fsrc, _fdst)

        print(f"    !!! APPROXIMATION: using full file bundle from pointing "
              f"{candidate} in place of {wanted_id} (same revolution "
              f"{rev}, different exact science window).")
        return wanted_id
    return None


def save_clusters(pointings, folder):
    if not os.path.exists(f"./{folder}"):
        os.mkdir(folder)
    with open(f"{folder}/pointings.pickle", "wb") as f:
        pickle.dump(pointings, f)


def load_clusters(folder, outliers=None):
    with open(f"{folder}/pointings.pickle", "rb") as f:
        pointings = pickle.load(f)

    if not outliers is None:
        pointings = remove_outlier_clusters(pointings, outliers)

    return pointings


def remove_outlier_clusters(pointings, outliers):
    new_pointings = []
    for cluster in pointings:
        was_in = False
        for cluster2 in outliers:
            assert cluster2[1] != cluster[0][0], "Outliers do not correspond to Clusters"
            if cluster2[0] == cluster[0][0]:
                was_in = True
                assert cluster2[1] == cluster[1][0], "Outliers do not correspond to Clusters"
        if not was_in:
            new_pointings.append(cluster)
    return tuple(new_pointings)


def load_outliers(path, id):
    with open(path, "rb") as f:
        outliers = pickle.load(f)[id]
    return outliers


class PointingClusters:
    def __init__(
        self,
        orbit_paths,
        min_angle_dif,
        max_angle_dif,
        max_time_dif,
        radius_around_source,
        min_time_elapsed,
        cluster_size_range,
        random_angle_dif_range=None,
        center_ra=83.6333,
        center_dec=22.0144,
    ):
        self._orbit_paths = orbit_paths
        self._min_angle_dif = min_angle_dif
        self._max_angle_dif = max_angle_dif
        self._max_time_dif = max_time_dif
        self._radius_around_source = radius_around_source
        self._min_time_elapsed = min_time_elapsed
        self._cluster_size_range = cluster_size_range
        self._random_angle_dif_range = random_angle_dif_range

        pointings = []
        self._get_scw_ids(center_ra, center_dec)
        cq = ClusteredQuery(
            self._scw_ids,
            angle_weight=0.,
            time_weight=1./self._max_time_dif,
            max_distance=1.,
            min_ang_distance=self._min_angle_dif,
            max_ang_distance=self._max_angle_dif,
            cluster_size_range=self._cluster_size_range,
            cluster_size_preference_threshold=tuple([5.0] * (self._cluster_size_range[1] - self._cluster_size_range[0])),
            failed_improvements_max=3,
            suboptimal_cluster_size=min(max(1, self._cluster_size_range[0]), self._cluster_size_range[1]-1),
            close_suboptimal_cluster_size=min(max(1, self._cluster_size_range[0]), self._cluster_size_range[1]-1)
        ).get_clustered_scw_ids()

        for size in range(self._cluster_size_range[0], self._cluster_size_range[1] + 1):
            for cluster in cq[size]:
                pointings_cluster = []
                for pointing in cluster:
                    for i, scw in enumerate(self._scw_ids):
                        if scw[0] == pointing:
                            pointings_cluster.append((pointing, self._scw_paths[i]))
                            break
                pointings.append(tuple(pointings_cluster))

        self.pointings = tuple(pointings)

    def _get_scw_ids(self, center_ra, center_dec, print_results=True):
        """
        Scans the Downloads-style layout: one pointing.fits per revolution
        folder, but each pointing.fits has ONE ROW PER INDIVIDUAL SCIENCE
        WINDOW (matched by an 8-character PTID_ISOC code) -- NOT one
        pointing for the whole revolution. Enumerating these individually
        (instead of collapsing the whole file into one artificial
        "pointing") is what lets the real clustering algorithm form
        genuine multi-pointing clusters.

        Geometry/substitute-geometry availability is checked ONCE PER
        REVOLUTION (not once per row) -- all rows in a revolution share
        the same confirmed-working geometry, which is both ~100x faster
        and avoids the near-total failure you get from checking each
        row's distinct timestamp independently.
        """
        print("=== Using LOCAL-ONLY mode (new pre-binned data, per-scw rows) ===")

        base_path = self._orbit_paths[0]
        print(f"Scanning: {base_path}")

        scw_ids = []
        paths = []
        n_checked = 0
        n_added = 0
        n_real = 0
        n_substituted = 0

        eb = np.geomspace(18, 2000, 5)
        emod = np.geomspace(18, 2000, 5)

        for item in sorted(os.listdir(base_path)):
            scw_dir = os.path.join(base_path, item)
            if not os.path.isdir(scw_dir):
                continue

            # Revolution folders are just numbers like 0422, 0727, etc.
            if not item.isdigit():
                continue

            pointing_file = os.path.join(scw_dir, "pointing.fits")
            if not os.path.exists(pointing_file):
                print(f"    Skipping revolution {item}: no pointing.fits")
                continue

            try:
                with fits.open(pointing_file) as hdul:
                    t = Table.read(hdul[1])
            except Exception as e:
                print(f"    Skipping revolution {item}: could not read pointing.fits ({e})")
                continue

            print(f"  Checking revolution: {item} ({len(t)} scw rows)")

            # Collect candidate rows first (duration filter only, no geometry check yet)
            candidates = []
            for row in t:
                n_checked += 1
                try:
                    tstart = float(row["TSTART"])
                    tstop = float(row["TSTOP"])
                    ra = float(row["RA_SPIX"])
                    dec = float(row["DEC_SPIX"])
                except Exception:
                    continue

                duration = (tstop - tstart) * 86400.0
                if duration <= self._min_time_elapsed:
                    continue

                ptid = str(row["PTID_ISOC"]).strip()
                t1 = at.Time(tstart + 2451544.5, format='jd').datetime
                time_start = datetime.strftime(t1, '%y%m%d %H%M%S')
                candidates.append((ptid, ra, dec, t1, time_start))

            if not candidates:
                print(f"    No candidate rows passed duration filter for {item}")
                continue

            # Check (and, via substitution, actually CACHE) geometry for
            # EVERY candidate row individually -- not just one probe per
            # revolution. A row that rides along on a neighbor's success
            # without its own files ever being cached will blow up later
            # inside MultinestClusterFit with a hard-to-trace network
            # hang or crash, since that step has no fallback of its own.
            # This is fast: no_network() makes each failed attempt raise
            # instantly (no real network round-trip), so checking every
            # row here costs milliseconds each, not the "stuck for half
            # an hour" cost of doing this unprotected at fit time.
            revolution_had_success = False
            for ptid, ra, dec, t1, time_start in candidates:
                row_ok = False
                used_substitution = False
                try:
                    with no_network():
                        dets = get_live_dets(time=time_start, event_types=["single"])
                        version = find_response_version(time_start)
                        ResponseRMFGenerator.from_time(time_start, dets[0], eb, emod, rsp_bases[version])
                    row_ok = True
                except Exception as e:
                    # Substitution gives every pointing of a revolution the SAME
                    # spacecraft geometry, which makes the modelled source pattern
                    # identical in all pointings of a cluster -> the freely fitted
                    # background absorbs the source completely and the likelihood
                    # is exactly flat (verified: ln L unchanged to 0.00 between
                    # K=1e-8 and the literature Crab flux). So it is OFF by
                    # default; pointings without their own real geometry are
                    # dropped instead.
                    substituted = (_try_substitute_nearby_geometry(str(e))
                                   if ALLOW_GEOMETRY_SUBSTITUTION else None)
                    if substituted is not None:
                        try:
                            with no_network():
                                dets = get_live_dets(time=time_start, event_types=["single"])
                                version = find_response_version(time_start)
                                ResponseRMFGenerator.from_time(time_start, dets[0], eb, emod, rsp_bases[version])
                            row_ok = True
                            used_substitution = True
                        except Exception:
                            row_ok = False

                if row_ok:
                    scw_ids.append([ptid, ra, dec, t1])
                    paths.append(scw_dir)
                    n_added += 1
                    revolution_had_success = True
                    if used_substitution:
                        n_substituted += 1
                    else:
                        n_real += 1

            if not revolution_had_success:
                print(f"    Skipping revolution {item}: no usable geometry in any of its {len(candidates)} rows")

        print(f"\n=== Summary ===")
        print(f"Total scw rows checked: {n_checked}")
        print(f"  of accepted rows: {n_real} used REAL geometry, {n_substituted} used SUBSTITUTED "
              f"(approximate, borrowed from a nearby same-revolution pointing) geometry "
              f"({100*n_substituted/max(n_real+n_substituted,1):.0f}% substituted)")
        print(f"Total good SCWs found: {n_added}")

        if len(scw_ids) == 0:
            print("ERROR: No valid SCWs found!")
            self._scw_ids = np.empty((0, 4), dtype=object)
            self._scw_paths = []
            return

        # ClusteredQuery requires its input sorted by start date
        order = np.argsort([row[3] for row in scw_ids])
        scw_ids = [scw_ids[i] for i in order]
        paths = [paths[i] for i in order]

        self._scw_ids = np.array(scw_ids, dtype=object)
        self._scw_paths = paths