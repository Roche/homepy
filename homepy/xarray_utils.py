#   Copyright 2026 F. Hoffmann-La Roche Ltd and PyMC Labs.
#   SPDX-License-Identifier: Apache-2.0
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

import numpy as np
import pandas as pd
import xarray as xr


def _encode_multiindex(ds, idxname):
    encoded = ds.reset_index(idxname)
    coords = dict(zip(ds.indexes[idxname].names, ds.indexes[idxname].levels))
    for coord in coords:
        encoded[coord] = coords[coord].values
    shape = [encoded.sizes[coord] for coord in coords]
    encoded[idxname] = np.ravel_multi_index(ds.indexes[idxname].codes, shape)
    encoded[idxname].attrs["compress"] = " ".join(ds.indexes[idxname].names)
    return encoded


def _decode_to_multiindex(encoded, idxname):
    names = encoded[idxname].attrs["compress"].split(" ")
    shape = [encoded.sizes[dim] for dim in names]
    indices = np.unravel_index(encoded[idxname].values, shape)
    arrays = np.array(
        [encoded[dim].values[index] for dim, index in zip(names, indices)]
    )
    mindex = pd.MultiIndex.from_arrays(arrays, names=names)

    decoded = xr.Dataset(
        {},
        dict(
            **{idxname: mindex},
            **{
                dim: encoded.coords[dim]
                for dim in encoded.dims
                if dim not in [idxname] + names
            },
        ),
    )
    for varname in encoded.data_vars:
        if idxname in encoded[varname].dims:
            decoded[varname] = (encoded[varname].dims, encoded[varname].values)
        else:
            decoded[varname] = encoded[varname]
    return decoded


def get_multiindex_dims(ds):
    return [
        dim
        for dim in ds.dims
        if isinstance(ds.coords[dim].indexes._indexes[dim], pd.MultiIndex)
    ]


def encode_multiindexes(ds):
    indexes = get_multiindex_dims(ds)
    for idxname in indexes:
        ds = _encode_multiindex(ds, idxname)
    return ds


def get_encoded_multiindex_dims(ds):
    return [dim for dim in ds.dims if "compress" in ds.coords[dim].attrs]


def decode_to_multiindexes(ds):
    indexes = get_encoded_multiindex_dims(ds)
    for idxname in indexes:
        ds = _decode_to_multiindex(ds, idxname)
    return ds


def ensure_numpy_dtypes(ds):
    """Cast pandas extension dtypes to plain numpy dtypes.

    Recent pandas versions use the pandas ``str`` extension dtype by default
    (e.g. for ``groupby`` indexes), which xarray preserves but the netcdf
    writers cannot encode.
    """
    coords = {}
    data_vars = {}
    for name, var in ds.variables.items():
        if not pd.api.types.is_extension_array_dtype(var.dtype):
            continue
        values = np.asarray(var.values)
        if pd.api.types.is_string_dtype(var.dtype):
            values = values.astype(str)
        target = coords if name in ds.coords else data_vars
        target[name] = (var.dims, values)
    if data_vars:
        ds = ds.assign(data_vars)
    if coords:
        ds = ds.assign_coords(coords)
    return ds


def save_to_netcdf(ds, *args, **kwargs):
    return ensure_numpy_dtypes(encode_multiindexes(ds)).to_netcdf(*args, **kwargs)


def read_from_netcdf(*args, **kwargs):
    return decode_to_multiindexes(xr.load_dataset(*args, **kwargs))
