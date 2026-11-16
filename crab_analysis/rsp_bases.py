import gc
from pyspi.utils.response.spi_response_data import ResponseDataRMF

_N_VERSIONS = 5


class _LazyRspBases:
    def __init__(self, n=_N_VERSIONS):
        self._n = n
        self._cache = {}

    def __getitem__(self, i):
        i = int(i)
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(f"response version {i} not in 0..{self._n - 1}")
        if i not in self._cache:
            print(f"rsp_bases: loading response version {i}")
            self._cache[i] = ResponseDataRMF.from_version(i)
        return self._cache[i]

    def __len__(self):
        return self._n

    def __iter__(self):
        return (self[i] for i in range(self._n))

    def loaded(self):
        return sorted(self._cache)

    def release(self, keep=()):
        for i in [k for k in self._cache if k not in set(keep)]:
            del self._cache[i]
        gc.collect()


rsp_bases = _LazyRspBases()
