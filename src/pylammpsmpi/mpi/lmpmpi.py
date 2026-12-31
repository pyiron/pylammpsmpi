# Copyright (c) Max-Planck-Institut für Eisenforschung GmbH - Computational Materials Design (CM) Department
# Distributed under the terms of "New BSD License", see the LICENSE file.

from ctypes import c_double, c_int

import numpy as np
from mpi4py import MPI

__author__ = "Sarath Menon, Jan Janssen"
__copyright__ = (
    "Copyright 2020, Max-Planck-Institut für Eisenforschung GmbH - "
    "Computational Materials Design (CM) Department"
)
__version__ = "1.0"
__maintainer__ = "Jan Janssen"
__email__ = "janssen@mpie.de"
__status__ = "production"
__date__ = "Feb 28, 2020"

# dict for extract atom methods
atom_properties = {
    "x": {"type": 3, "gtype": 1, "dim": 3},
    "mass": {"type": 2, "gtype": 1, "dim": 1},
    "id": {"type": 0, "gtype": 0, "dim": 1},
    "type": {"type": 0, "gtype": 0, "dim": 1},
    "mask": {"type": 0, "gtype": 0, "dim": 1},
    "v": {"type": 3, "gtype": 1, "dim": 3},
    "f": {"type": 3, "gtype": 1, "dim": 3},
    "molecule": {"type": 0, "gtype": 0, "dim": 1},
    "q": {"type": 2, "gtype": 1, "dim": 1},
    "mu": {"type": 3, "gtype": 1, "dim": 3},
    "omega": {"type": 3, "gtype": 1, "dim": 3},
    "angmom": {"type": 3, "gtype": 1, "dim": 3},
    "torque": {"type": 3, "gtype": 1, "dim": 3},
    "radius": {"type": 2, "gtype": 1, "dim": 1},
    "image": {"type": 2, "gtype": 0, "dim": 3},
    # we can add more quantities as needed
    # taken directly from atom.cpp -> extract()
}


def extract_compute(job, funct_args):
    def convert_data(val, type, length, width):
        data = []
        if type == 2:
            for i in range(length):
                dummy = []
                for j in range(width):
                    dummy.append(val[i][j])
                data.append(np.array(dummy))
            data = np.array(data)
        elif type == 1:
            for i in range(length):
                data.append(val[i])
            data = np.array(data)
        else:
            data = val
        return data

    id = funct_args[0]
    style = funct_args[1]
    type = funct_args[2]
    length = funct_args[3]
    width = funct_args[4]

    filtered_args = [id, style, type]
    if style == 0:
        val = job.extract_compute(*filtered_args)
        return convert_data(val=val, type=type, length=length, width=width)
    elif style == 1:  # per atom property
        val = _gather_data_from_all_processors(
            data=job.numpy.extract_compute(*filtered_args)
        )
        length = job.get_natoms()
        if MPI.COMM_WORLD.rank == 0:
            return convert_data(val=val, type=type, length=length, width=width)
        else:
            return val
    else:  # Todo
        raise ValueError("Local style is currently not supported")


def get_version(job, funct_args):
    return job.version()


def get_file(job, funct_args):
    job.file(*funct_args)
    return 1


def commands_list(job, funct_args):
    job.commands_list(funct_args)
    return 1


def commands_string(job, funct_args):
    job.commands_string(funct_args)
    return 1


def extract_setting(job, funct_args):
    return job.extract_setting(*funct_args)


def extract_global(job, funct_args):
    return job.extract_global(*funct_args)


def extract_box(job, funct_args):
    return job.extract_box(*funct_args)


def extract_atom(job, funct_args):
    # extract atoms return an internal data type
    # this has to be reformatted
    name = str(funct_args[0])
    if name not in atom_properties:
        return []

    # this block prevents error when trying to access values
    # that do not exist
    try:
        val = job.extract_atom(name, atom_properties[name]["type"])
    except ValueError:
        return []
    # this is per atom quantity and each process only stores the atoms
    # in its own domain - first dimension
    nlocal = job.extract_setting("nlocal")
    # second dim is from dict
    dim = atom_properties[name]["dim"]
    data = []
    if dim > 1:
        for i in range(nlocal):
            dummy = [val[i][x] for x in range(dim)]
            data.append(dummy)
    else:
        data = [val[x] for x in range(nlocal)]

    # same order of the atoms as in extract_compute()
    return np.array(_gather_data_from_all_processors(data=data))


def extract_fix(job, funct_args):
    return job.extract_fix(*funct_args)


def extract_variable(job, funct_args):
    # in the args - if the third one,
    # which is the type is 1 - a lammps array is returned
    if funct_args[2] == 1:
        data = _gather_data_from_all_processors(
            data=job.numpy.extract_variable(*funct_args)
        )
        if MPI.COMM_WORLD.rank == 0:
            return np.array(data)
        else:
            return np.array([])
    else:
        # if type is 1 - reformat file
        try:
            data = job.extract_variable(*funct_args)
        except ValueError:
            return []
        return data


def get_natoms(job, funct_args):
    return job.get_natoms()


def set_variable(job, funct_args):
    return job.set_variable(*funct_args)


def reset_box(job, funct_args):
    job.reset_box(*funct_args)
    return 1


def gather_atoms(job, funct_args):
    # extract atoms return an internal data type
    # this has to be reformatted
    name = str(funct_args[0])
    if name not in atom_properties:
        return []

    # this block prevents error when trying to access values
    # that do not exist
    try:
        val = job.gather_atoms(
            name, atom_properties[name]["gtype"], atom_properties[name]["dim"]
        )
    except ValueError:
        return []
    # this is per atom quantity - so get
    # number of atoms - first dimension
    val = list(val)
    dim = atom_properties[name]["dim"]
    data = [val[x : x + dim] for x in range(0, len(val), dim)] if dim > 1 else list(val)
    return np.array(data)


def gather_atoms_concat(job, funct_args):
    # extract atoms return an internal data type
    # this has to be reformatted
    name = str(funct_args[0])
    if name not in atom_properties:
        return []

    # this block prevents error when trying to access values
    # that do not exist
    try:
        val = job.gather_atoms_concat(
            name, atom_properties[name]["gtype"], atom_properties[name]["dim"]
        )
    except ValueError:
        return []
    # this is per atom quantity - so get
    # number of atoms - first dimension
    val = list(val)
    dim = atom_properties[name]["dim"]
    data = [val[x : x + dim] for x in range(0, len(val), dim)] if dim > 1 else list(val)
    return np.array(data)


def gather_atoms_subset(job, funct_args):
    # convert to ctypes
    name = str(funct_args[0])
    lenids = int(funct_args[1])
    ids = funct_args[2]

    # prep ids
    cids = (lenids * c_int)()
    for i in range(lenids):
        cids[i] = ids[i]

    if name not in atom_properties:
        return []

    # this block prevents error when trying to access values
    # that do not exist
    try:
        val = job.gather_atoms_subset(
            name,
            atom_properties[name]["gtype"],
            atom_properties[name]["dim"],
            lenids,
            cids,
        )
    except ValueError:
        return []
    # this is per atom quantity - so get
    # number of atoms - first dimension
    val = list(val)
    dim = atom_properties[name]["dim"]
    data = [val[x : x + dim] for x in range(0, len(val), dim)] if dim > 1 else list(val)
    return np.array(data)


def create_atoms(job, funct_args):
    job.create_atoms(*funct_args)
    return 1


def has_exceptions(job, funct_args):
    return job.has_exceptions


def has_gzip_support(job, funct_args):
    return job.has_gzip_support


def has_png_support(job, funct_args):
    return job.has_png_support


def has_jpeg_support(job, funct_args):
    return job.has_jpeg_support


def has_ffmpeg_support(job, funct_args):
    return job.has_ffmpeg_support


def installed_packages(job, funct_args):
    return job.installed_packages


def set_fix_external_callback(job, funct_args):
    """
    Follows the signature of LAMMPS's set_fix_external_callback(fix_id, callback, caller=None).
    This layer has access to the actual LAMMPS instance.
    If present, the placeholder for the LAMMPS instance is replaced with the actual instance before calling the callback.
    """

    def convert(variable):
        if variable == "pylammpsmpi.lammps.reference":
            return job
        else:
            return variable

    if len(funct_args) == 3:
        if isinstance(funct_args[2], list):
            funct_args[2] = [convert(variable=a) for a in funct_args[2]]
        elif isinstance(funct_args[2], dict):
            funct_args[2] = {k: convert(variable=v) for k, v in funct_args[2].items()}
        else:
            funct_args[2] = convert(variable=funct_args[2])
    job.set_fix_external_callback(*funct_args)
    return 1


def get_neighlist(job, funct_args):
    """
    Convert the NeighList into a plain, picklable list of
    (atom index, list of neighbor indices) tuples, since the NeighList
    object itself holds a reference to the lammps instance and cannot be
    pickled across the executor process boundary.
    """
    neighlist = job.get_neighlist(*funct_args)
    if neighlist is None:
        return None
    return [
        (iatom, [neighbors[k] for k in range(numneigh)])
        for iatom, numneigh, neighbors in neighlist
    ]


def find_pair_neighlist(job, funct_args):
    return job.find_pair_neighlist(*funct_args)


def find_fix_neighlist(job, funct_args):
    return job.find_fix_neighlist(*funct_args)


def find_compute_neighlist(job, funct_args):
    return job.find_compute_neighlist(*funct_args)


def get_neighlist_size(job, funct_args):
    return job.get_neighlist_size(*funct_args)


def get_neighlist_element_neighbors(job, funct_args):
    """
    Convert the ctypes c_int pointer to neighbor indices into a plain
    Python list, since ctypes objects containing pointers cannot be
    pickled across the executor process boundary.
    """
    iatom, numneigh, neighbors = job.get_neighlist_element_neighbors(*funct_args)
    return iatom, [neighbors[k] for k in range(numneigh)]


def get_thermo(job, funct_args):
    return np.array(job.get_thermo(*funct_args))


def scatter_atoms(job, funct_args):
    name = str(funct_args[0])
    py_vector = funct_args[1]
    # now see if its an integer or double type- but before flatten
    py_vector = np.array(py_vector).flatten()

    if atom_properties[name]["gtype"] == 0:
        c_vector = (len(py_vector) * c_int)(*py_vector)
    else:
        c_vector = (len(py_vector) * c_double)(*py_vector)

    job.scatter_atoms(
        name, atom_properties[name]["gtype"], atom_properties[name]["dim"], c_vector
    )
    return 1


def scatter_atoms_subset(job, funct_args):
    name = str(funct_args[0])
    lenids = int(funct_args[2])
    ids = funct_args[3]

    # prep ids
    cids = (lenids * c_int)()
    for i in range(lenids):
        cids[i] = ids[i]

    py_vector = funct_args[1]
    # now see if its an integer or double type- but before flatten
    py_vector = np.array(py_vector).flatten()

    if atom_properties[name]["gtype"] == 0:
        c_vector = (len(py_vector) * c_int)(*py_vector)
    else:
        c_vector = (len(py_vector) * c_double)(*py_vector)

    job.scatter_atoms_subset(
        name,
        atom_properties[name]["gtype"],
        atom_properties[name]["dim"],
        lenids,
        cids,
        c_vector,
    )
    return 1


def command(job, funct_args):
    job.command(funct_args)
    return 1


def activate_mliappy(job, funct_args):
    from lammps.mliap import activate_mliappy as _activate  # noqa: PLC0415

    _activate(job)
    return 1


def activate_mliappy_kokkos(job, funct_args):
    from lammps.mliap import activate_mliappy_kokkos as _activate  # noqa: PLC0415

    _activate(job)
    return 1


def mliappy_load_model(job, funct_args):
    from lammps.mliap import load_model as _load  # noqa: PLC0415

    model = funct_args[0]
    _load(model)
    return 1


def mliappy_load_model_kokkos(job, funct_args):
    from lammps.mliap import load_model_kokkos as _load  # noqa: PLC0415

    model = funct_args[0]
    _load(model)
    return 1


def mliappy_load_unified(job, funct_args):
    from lammps.mliap import load_unified as _load  # noqa: PLC0415

    model = funct_args[0]
    _load(model)
    return 1


def mliappy_load_unified_kokkos(job, funct_args):
    from lammps.mliap import load_unified_kokkos as _load  # noqa: PLC0415

    model = funct_args[0]
    _load(model)
    return 1


def select_cmd(argument):
    """
    Select a lammps command

    Args:
        argument (str): [close, extract_compute, get_thermo, scatter_atoms, command, gather_atoms]

    Returns:
        function: the selected function
    """
    switcher = {
        f.__name__: f
        for f in [
            extract_compute,
            get_version,
            get_file,
            commands_list,
            commands_string,
            extract_setting,
            extract_global,
            extract_box,
            extract_atom,
            extract_fix,
            extract_variable,
            get_natoms,
            set_variable,
            reset_box,
            gather_atoms_concat,
            gather_atoms_subset,
            scatter_atoms_subset,
            create_atoms,
            has_exceptions,
            has_gzip_support,
            has_png_support,
            has_jpeg_support,
            has_ffmpeg_support,
            installed_packages,
            set_fix_external_callback,
            get_neighlist,
            find_pair_neighlist,
            find_fix_neighlist,
            find_compute_neighlist,
            get_neighlist_size,
            get_neighlist_element_neighbors,
            get_thermo,
            scatter_atoms,
            command,
            gather_atoms,
            activate_mliappy,
            activate_mliappy_kokkos,
            mliappy_load_model,
            mliappy_load_model_kokkos,
            mliappy_load_unified,
            mliappy_load_unified_kokkos,
        ]
    }
    return switcher.get(argument)


def _gather_data_from_all_processors(data):
    data_gather = MPI.COMM_WORLD.gather(data, root=0)
    if MPI.COMM_WORLD.rank == 0:
        return [v for vl in data_gather for v in vl]
    else:
        return []
