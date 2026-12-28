"""Read the Plato data that its Python interface does not export.

The electron-heavy energy transfer (TE) of an ionized mixture needs data
that Plato forms when it starts and keeps in Fortran module variables:
the electron-neutral Q(1,1) table (``Q_11_table``, transport_data.F90),
the interactions that read it, the component masses ``mass_comp`` that
the relaxation frequency divides by (thermo_data.F90) and the largest
cation charge ``Zh_max``. ``plato.Thermochemistry`` has no getter for
them, so they are read here from the loaded library, through the symbols
that gfortran exports for module variables, and the layout of its array
descriptors (gfortran 8 and later).

TODO: replace this module by getters of Plato's Python interface once it
has them.
"""

import ctypes

import numpy as np


class _DescriptorType(ctypes.Structure):
    _fields_ = [
        ("elem_len", ctypes.c_size_t),
        ("version", ctypes.c_int),
        ("rank", ctypes.c_byte),
        ("type", ctypes.c_byte),
        ("attribute", ctypes.c_short),
    ]


class _Dimension(ctypes.Structure):
    _fields_ = [
        ("stride", ctypes.c_ssize_t),
        ("lower_bound", ctypes.c_ssize_t),
        ("upper_bound", ctypes.c_ssize_t),
    ]


def _descriptor_class(rank):
    class Descriptor(ctypes.Structure):
        _fields_ = [
            ("base_addr", ctypes.c_void_p),
            ("offset", ctypes.c_ssize_t),
            ("dtype", _DescriptorType),
            ("span", ctypes.c_ssize_t),
            ("dim", _Dimension * rank),
        ]
    return Descriptor


def _library():
    from plato import _lib
    return _lib._lib


def _symbol(module, name):
    # gfortran's name of a module variable: __<module>_MOD_<name>, with
    # the leading underscore of the platform's C names stripped by ctypes.
    return f"__plato_{module}_MOD_{name.lower()}"


def module_scalar(module, name, ctype):
    """:returns: The value of a scalar module variable."""
    return ctype.in_dll(_library(), _symbol(module, name)).value


def module_array(module, name, rank, ctype):
    """:returns: A copy of an allocatable module array as a NumPy array
        indexed from 0, or an empty array when it is not allocated.
    """
    descriptor = _descriptor_class(rank).in_dll(
        _library(), _symbol(module, name))
    if not descriptor.base_addr:
        return np.empty((0,) * rank, dtype=np.dtype(ctype))
    if descriptor.dtype.rank != rank:
        raise ValueError(f"{name}: rank {descriptor.dtype.rank}, not {rank}")
    if descriptor.dtype.elem_len != ctypes.sizeof(ctype):
        raise ValueError(
            f"{name}: element of {descriptor.dtype.elem_len} bytes, "
            f"not {ctypes.sizeof(ctype)}")
    shape = tuple(
        descriptor.dim[k].upper_bound - descriptor.dim[k].lower_bound + 1
        for k in range(rank)
    )
    values = np.empty(shape, dtype=np.dtype(ctype))
    base = ctypes.cast(descriptor.base_addr, ctypes.POINTER(ctype))
    for index in np.ndindex(*shape):
        element = descriptor.offset + sum(
            (index[k] + descriptor.dim[k].lower_bound)
            * descriptor.dim[k].stride
            for k in range(rank)
        )
        values[index] = base[element]
    return values


def electron_heavy_transfer_data():
    """:returns: What Plato's TE term reads at the state of the live
        library, as plain Python data (so that a recording of Plato can
        hold it): the component masses [kg], the largest cation charge,
        the electron-neutral table (its range and, per interaction, the
        0-based index of the neutral and its Q(1,1) [m^2] at the nodes)
        and the 0-based indices of the cations in the electron-ion
        attractive interactions.
    """
    double, integer = ctypes.c_double, ctypes.c_int32
    pair = module_array("transport_data", "ij_pair_el_inter", 2, integer)
    table = module_array("transport_data", "q_11_table", 2, double)
    neutral_interactions = module_array(
        "transport_data", "ij_en_inter", 1, integer)
    ion_interactions = module_array(
        "transport_data", "ij_ei_at_inter", 1, integer)
    # Fortran indices are 1-based: interaction ij holds components
    # pair(1, ij), pair(2, ij), the heavy one second.
    return {
        "mass_comp": module_array(
            "thermo_data", "mass_comp", 1, double).tolist(),
        "charges": module_array(
            "thermo_data", "charge_comp_int", 1, integer).tolist(),
        "zh_max": int(module_scalar("thermo_data", "zh_max", integer)),
        "table_minimum": float(module_scalar(
            "transport_data", "tmin_table_coll", double)),
        "table_maximum": float(module_scalar(
            "transport_data", "tmax_table_coll", double)),
        "table_inverse_step": float(module_scalar(
            "transport_data", "ov_dt_table_coll", double)),
        "electron_neutral_components": [
            int(pair[1, ij - 1]) - 1 for ij in neutral_interactions],
        "electron_neutral_q11": [
            table[:, ij - 1].tolist() for ij in neutral_interactions],
        "electron_ion_components": [
            int(pair[1, ij - 1]) - 1 for ij in ion_interactions],
    }
