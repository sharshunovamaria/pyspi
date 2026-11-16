from dataclasses import dataclass, asdict 
from asciitree import LeftAligned
from asciitree.drawing import BOX_DOUBLE, BoxStyle
from typing import Union
from datetime import datetime, timedelta
import warnings 
from astroquery.heasarc import Heasarc, Conf
import astropy.units as u
from astropy.coordinates import SkyCoord
import pandas as pd 
import numpy as np

heasarc = Heasarc()
Conf.server.set('https://www.isdc.unige.ch/browse/w3query.pl')

def _to_print_dict(conf):
    out = {}

    if not isinstance(conf, dict):

        dummy = {}
        dummy[f"{conf}"] = {}

        return dummy
    
    else:
        for k, v in conf.items():

            text = f"{k}"

            out[text] = _to_print_dict(v)

    return out


class BaseDataClass:
    def show(self):
        final = {}
        final[type(self).__name__] = _to_print_dict(asdict(self))
        tr = LeftAligned(draw=BoxStyle(gfx=BOX_DOUBLE, horiz_len=1))
        print(tr(final))

        
@dataclass
class Range(BaseDataClass):
    """
    Simple dataclass that represents a range
    """
    min_val: Union[str, float, None] = None 
    max_val: Union[str, float, None] = None 
    
    
@dataclass
class Filter(BaseDataClass):
    """
    Dataclass to handle the filter parameters
    """
    SCW_ID: Union[str, None] = None 
    SCW_VER: Union[int, None] = None 
    SCW_TYPE: Union[int, None] = None 
    RA_X: Union[Range, None] = None
    DEC_X: Union[Range, None] = None
    TIME: Union[Range, None] = None
    #END_DATE: Union[Range, None] = None
    TIME_ELAPSED: Union[Range, None] = None
    OBS_ID: Union[str, None] = None
    OBS_TYPE: Union[str, None]  = None
    PS: Union[str, None]  = None
    PI_NAME: Union[str, None]  = None
    GOOD_SPI: Union[Range, None]  = None
    GOOD_PICSIT: Union[Range, None] = None
    GOOD_JMEX: Union[Range, None] = None
    GOOD_JMEX1: Union[Range, None] = None
    GOOD_JMEX2: Union[Range, None] = None
    GOOD_OMC: Union[Range, None] = None
    DSIZE: Union[Range, None] = None
    _SEARCH_OFFSET: Union[Range, None] = None
    
    
@dataclass
class SearchQuery(BaseDataClass):
    """
    Dataclass to handle the inital search query parameters
    """
    object_name: Union[str, None] = None
    position: Union[SkyCoord, None] = None
    radius: Union[float, str, None] = None
    mission: Union[str, None] = "integral_rev3_scw"
    sortvar: Union[str, None] = "START_DATE"
    resultmax: Union[int, None] = 0
    
    @property
    def object_dict(self):
        """
        Get dict for the object modus => drop radius and position
        :returns:
        """
        dic = asdict(self)
        dic.pop("radius")
        dic.pop("position")
        return dic
    
    @property
    def region_dict(self):
        """
        Get dict for the region modus => drop object_name
        :returns:
        """
        dic = asdict(self)
        dic.pop("object_name")
        return dic
    

class IntegralQuery:
    def __init__(self, search_query: SearchQuery):
        assert (search_query.object_name is not None or 
                (search_query.position is not None and search_query.radius is not None))

        if search_query.object_name:
            self._table = heasarc.query_object(**search_query.object_dict)
        else:
            print("Executing patched HEASARC query for PointingClusters...")
            coords = search_query.position
            radius = float(str(search_query.radius).replace('degree', '').replace('deg', '').strip())

            adql = f"""
            SELECT SCW_ID, RA, DEC, START_DATE, END_DATE, SCW_VER, SCW_TYPE, ScW_Type
            FROM intscw 
            WHERE CONTAINS(POINT('ICRS', ra, dec), 
                           CIRCLE('ICRS', {coords.ra.deg}, {coords.dec.deg}, {radius})) = 1
            ORDER BY START_DATE
            """
            try:
                tap_result = heasarc.query_tap(query=adql.strip(), maxrec=20000)
                print(f"Query successful - retrieved {len(tap_result)} SCWs")
                self._table = tap_result.to_table()
            except Exception as e:
                print(f"HEASARC TAP failed: {e}")
                raise

        self._format_table()

    def _format_table(self):
        self._table.convert_bytestring_to_unicode()
        self._table = self._table.to_pandas()

        # Normalize column names (important!)
        self._table.columns = [col.upper() for col in self._table.columns]

        int_columns = ["SCW_VER"]
        float_columns = ["RA", "DEC"]
        string_columns = ["SCW_ID", "SCW_TYPE", "SCWTYPE", "OBS_TYPE", "OBS_ID"]
        datetime_columns = ["START_DATE", "END_DATE"]

        for c in int_columns:
            if c in self._table.columns:
                self._table[c] = pd.to_numeric(self._table[c], errors='coerce').astype('Int64')

        for c in float_columns:
            if c in self._table.columns:
                self._table[c] = pd.to_numeric(self._table[c], errors='coerce')

        for c in string_columns:
            if c in self._table.columns:
                self._table[c] = self._table[c].astype(str).str.strip()

        for c in datetime_columns:
            if c in self._table.columns:
                self._table[c] = pd.to_datetime(self._table[c], errors='coerce')

    def _internal_apply_filter(self, filter_ob):
        new_table = self._table.copy()
        for key, value in asdict(filter_ob).items():
            if value:
                if isinstance(value, dict):  # Range
                    # skip for now or handle later
                    continue
                else:
                    # Try both uppercase and original
                    col = key.upper()
                    if col in new_table.columns:
                        new_table = new_table[new_table[col] == value]
                    elif key in new_table.columns:
                        new_table = new_table[new_table[key] == value]
        return new_table

    def apply_filter(self, filter_ob: Filter, return_coordinates=False, remove_duplicates=True):
        new_table = self._internal_apply_filter(filter_ob)

        if remove_duplicates and 'SCW_ID' in new_table.columns:
            new_table = new_table.drop_duplicates("SCW_ID", keep="last")

        if not return_coordinates:
            return new_table["SCW_ID"].to_numpy() if 'SCW_ID' in new_table.columns else np.array([])
        else:
            ra_col = 'RA' if 'RA' in new_table.columns else 'RA_X'
            dec_col = 'DEC' if 'DEC' in new_table.columns else 'DEC_X'
            return np.column_stack((
                new_table["SCW_ID"].to_numpy(),
                new_table[ra_col].to_numpy(),
                new_table[dec_col].to_numpy(),
                new_table["START_DATE"].dt.to_pydatetime()
            ))
            
    def apply_filter_on_revolutions(self, filter_ob: Filter):
        new_table = self._internal_apply_filter(filter_ob)
        new_table = new_table["SCW_ID"].to_numpy()
        revolutions = {}
        for pointing in new_table:
            if pointing[:4] in revolutions:
                revolutions[pointing[:4]] += 1
            else:
                revolutions[pointing[:4]] = 1
        return revolutions
        
    
    @property
    def table(self):
        """
        :returns: Base Table of Query
        """
        return self._table