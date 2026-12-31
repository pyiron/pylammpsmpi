import platform
import logging
import subprocess
import unittest
import os
from unittest import mock

import numpy as np
from ase.atoms import Atoms
from ase.build import bulk
from ase.calculators.lammps.coordinatetransform import Prism
from ase.constraints import FixAtoms, FixCom, FixedPlane
from executorlib import SingleNodeExecutor

from pylammpsmpi import LammpsASELibrary, LammpsLibrary
from pylammpsmpi.wrapper.ase import (
    cell_is_skewed,
    get_fixed_atom_boolean_vector,
    get_lammps_indicies_from_ase_indices,
    get_lammps_indicies_from_ase_structure,
    get_species_indices_dict,
    get_species_symbols,
    get_structure_indices,
    set_selective_dynamics,
)
from pylammpsmpi.wrapper.concurrent import init_function


def _mpiexec_is_openmpi():
    try:
        version = subprocess.run(
            ["mpiexec", "--version"], capture_output=True, text=True
        ).stdout
    except OSError:
        return False
    return "Open MPI" in version


class TestLammpsASELibrary(unittest.TestCase):
    def test_static(self):
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=None,
            library=LammpsLibrary(cores=2),
            disable_log_file=True,
        )
        structure = bulk("Al", cubic=True).repeat([2, 2, 2])
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
            atom_style="atomic",
            el_eam_lst=["Al"],
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
        lmp.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_cells_getter(), structure.cell.array))
        )
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.04342932384411341)
        )
        self.assertTrue(
            np.isclose(lmp.interactive_energy_tot_getter(), -0.04342932384411341)
        )
        self.assertTrue(np.isclose(np.sum(lmp.interactive_forces_getter()), 0.0))
        self.assertTrue(np.isclose(lmp.interactive_volume_getter(), 531.4409999999999))
        self.assertTrue(
            np.all(lmp.interactive_indices_getter() == [1] * len(structure))
        )
        self.assertEqual(lmp.interactive_steps_getter(), 0)
        self.assertEqual(lmp.interactive_temperatures_getter(), 0)
        self.assertTrue(
            np.isclose(
                np.sum(lmp.interactive_pressures_getter()), -0.015661731917941832
            )
        )
        self.assertEqual(np.sum(lmp.interactive_velocities_getter()), 0.0)
        self.assertTrue(np.isclose(np.sum(lmp.interactive_positions_getter()), 291.6))
        lmp.interactive_cells_setter(cell=1.01 * structure.cell.array)
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.all(
                np.isclose(lmp.interactive_cells_getter(), 1.01 * structure.cell.array)
            )
        )
        lmp.close()

    def test_small_displacement(self):
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=None,
            library=LammpsLibrary(cores=2),
            disable_log_file=True,
        )
        structure = bulk("Al", cubic=True)
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
            atom_style="atomic",
            el_eam_lst=["Al"],
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
        lmp.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), structure.positions))
        )
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.04342932384411341)
        )
        positions = structure.positions.copy()
        positions[0] += np.array([0.1, 0.1, 0.1])
        lmp.interactive_positions_setter(positions=positions)
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.043829529274767506)
        )
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), positions))
        )
        lmp.close()

    def test_velocities(self):
        log_file = "test_ase_velocities.log"
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=log_file,
            library=None,
            disable_log_file=False,
        )
        structure = bulk("Al", cubic=True)
        velocities_initial = np.array(
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        )
        structure.set_velocities(velocities_initial)
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
            atom_style="atomic",
            el_eam_lst=["Al"],
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
        lmp.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), structure.positions))
        )
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.04342932384411341)
        )
        self.assertTrue(
            np.all(np.equal(lmp.interactive_velocities_getter(), velocities_initial))
        )
        positions = structure.positions.copy()
        positions[0] += np.array([0.1, 0.1, 0.1])
        lmp.interactive_positions_setter(positions=positions)
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.043829529274767506)
        )
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), positions))
        )
        lmp.close()
        self.assertTrue(os.path.exists(log_file))
        os.remove(log_file)

    @unittest.skipIf(platform.system() == "Darwin", "Skipping test for now")
    def test_small_displacement_skewed(self):
        log_file = "log.lammps"
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=2,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=None,
            library=None,
            disable_log_file=False,
        )
        structure = bulk("Al").repeat([2, 2, 2])
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
            atom_style="atomic",
            el_eam_lst=["Al"],
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
        lmp.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), structure.positions))
        )
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.04342932384411341)
        )
        positions = structure.positions.copy()
        positions[0] += np.array([0.1, 0.1, 0.1])
        lmp.interactive_positions_setter(positions=positions)
        lmp.interactive_lib_command("run 0")
        self.assertTrue(
            np.isclose(lmp.interactive_energy_pot_getter(), -0.0440227281853079)
        )
        self.assertTrue(
            np.all(np.isclose(lmp.interactive_positions_getter(), positions))
        )
        lmp.close()
        self.assertTrue(os.path.exists(log_file))
        os.remove(log_file)

    def test_static_with_statement(self):
        structure = bulk("Al").repeat([2, 2, 2])
        working_directory = os.path.abspath(os.getcwd())
        with LammpsASELibrary(
            working_directory=working_directory,
            hostname_localhost=True,
            cores=2,
            comm=None,
            logger=None,
            log_file=None,
            library=None,
            disable_log_file=False,
        ) as lmp:
            lmp.interactive_structure_setter(
                structure=structure,
                units="lj",
                dimension=3,
                boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
                atom_style="atomic",
                el_eam_lst=["Al"],
                calc_md=False,
            )
            lmp.interactive_lib_command("pair_style lj/cut 6.0")
            lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
            lmp.interactive_lib_command(
                command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
            )
            lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
            lmp.interactive_lib_command("run 0")
            self.assertTrue(
                np.isclose(lmp.interactive_energy_pot_getter(), -0.04342932384411333)
            )
            self.assertTrue(
                np.isclose(lmp.interactive_energy_tot_getter(), -0.04342932384411333)
            )
            self.assertTrue(np.isclose(np.sum(lmp.interactive_forces_getter()), 0.0))
            self.assertTrue(
                np.isclose(lmp.interactive_volume_getter(), 132.86024999999998)
            )
            self.assertTrue(
                np.all(lmp.interactive_indices_getter() == [1] * len(structure))
            )
            self.assertEqual(lmp.interactive_steps_getter(), 0)
            self.assertEqual(lmp.interactive_temperatures_getter(), 0)
            self.assertTrue(
                np.isclose(
                    np.sum(lmp.interactive_pressures_getter()), -0.015661731917941825
                )
            )
            self.assertEqual(np.sum(lmp.interactive_velocities_getter()), 0.0)
        self.assertTrue(os.path.exists(os.path.join(working_directory, "log.lammps")))
        os.remove(os.path.join(working_directory, "log.lammps"))

    def _launch_commands(self, **kwargs):
        # Record every command started via subprocess.Popen, while still launching it.
        with mock.patch("subprocess.Popen", wraps=subprocess.Popen) as popen:
            with LammpsASELibrary(
                working_directory=os.path.abspath(os.getcwd()),
                hostname_localhost=True,
                cores=2,
                **kwargs,
            ):
                pass
        return [
            call.kwargs["args"] if "args" in call.kwargs else call.args[0]
            for call in popen.call_args_list
        ]

    def test_oversubscribe_reaches_mpiexec_command(self):
        if not _mpiexec_is_openmpi():
            self.skipTest("--oversubscribe is an Open MPI option, not MPICH")
        commands = self._launch_commands(oversubscribe=True)
        self.assertTrue(any("--oversubscribe" in command for command in commands))

    def test_oversubscribe_default_not_in_mpiexec_command(self):
        commands = self._launch_commands()
        self.assertFalse(any("--oversubscribe" in command for command in commands))

    def _set_displaced_structure(self, lmp, cubic):
        structure = bulk("Al", cubic=cubic).repeat([3, 3, 3])
        structure.rattle(0.15, seed=1)
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary="p p p",
            atom_style="atomic",
            el_eam_lst=["Al"],
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.04")
        lmp.interactive_lib_command("run 0")
        return structure

    def test_interactive_stress_getter_parallel(self):
        for cubic in [True, False]:
            with self.subTest(cubic=cubic):
                with LammpsASELibrary() as lmp:
                    self._set_displaced_structure(lmp=lmp, cubic=cubic)
                    stress_serial = lmp.interactive_stress_getter()
                with LammpsASELibrary(cores=2, hostname_localhost=True) as lmp:
                    self._set_displaced_structure(lmp=lmp, cubic=cubic)
                    stress_parallel = lmp.interactive_stress_getter()
                self.assertGreater(np.abs(stress_serial).max(), 0.0)
                self.assertTrue(
                    np.allclose(stress_parallel, stress_serial, rtol=1e-6, atol=0.0)
                )

    def test_executor_with_one_core(self):
        def calculate(lmp):
            structure = self._set_displaced_structure(lmp=lmp, cubic=True)
            lmp.interactive_positions_setter(positions=structure.positions + 0.1)
            lmp.interactive_indices_setter(
                indices=np.zeros(len(structure), dtype=int), el_eam_lst=["Al"]
            )
            return [
                lmp.interactive_positions_getter(),
                lmp.interactive_indices_getter(),
                lmp.interactive_stress_getter(),
            ]

        with LammpsASELibrary() as lmp:
            results_serial = calculate(lmp=lmp)
        with SingleNodeExecutor(
            block_allocation=True,
            max_workers=1,
            init_function=init_function,
            hostname_localhost=True,
        ) as exe:
            with LammpsASELibrary(cores=1, executor=exe) as lmp:
                results_executor = calculate(lmp=lmp)
        for serial, executor in zip(results_serial, results_executor):
            self.assertTrue(np.allclose(executor, serial, atol=1e-14))

    def test_interactive_indices_setter(self):
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=None,
            log_file=None,
            library=LammpsLibrary(cores=2),
            disable_log_file=True,
        )
        structure = bulk("Al", a=4.0, cubic=True).repeat([2, 2, 2])
        chemical_symbol_lst = np.array(structure.get_chemical_symbols())
        chemical_symbol_lst[:4] = "Au"
        structure.set_chemical_symbols(chemical_symbol_lst)
        el_eam_lst = ["Al", "Au"]
        lmp.interactive_structure_setter(
            structure=structure,
            units="lj",
            dimension=3,
            boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
            atom_style="atomic",
            el_eam_lst=el_eam_lst,
            calc_md=False,
        )
        lmp.interactive_lib_command("pair_style lj/cut 6.0")
        lmp.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.0")
        lmp.interactive_lib_command("pair_coeff 1 2 1.0 1.5 4.0")
        lmp.interactive_lib_command("pair_coeff 2 2 1.0 2.0 4.0")
        lmp.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp.interactive_lib_command(command="thermo_modify format float %20.15g")
        lmp.interactive_lib_command("run 0")
        original_types = lmp.interactive_indices_getter()
        self.assertTrue(np.any(original_types == 2))

        # remap every atom onto the first species in el_eam_lst ("Al")
        all_al_indices = np.zeros(len(structure), dtype=int)
        lmp.interactive_indices_setter(indices=all_al_indices, el_eam_lst=el_eam_lst)
        updated_types = lmp.interactive_indices_getter()
        self.assertTrue(np.all(updated_types == 1))
        self.assertFalse(np.array_equal(original_types, updated_types))
        lmp.close()


class TestASEHelperFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure_skewed = bulk("Al").repeat([2, 2, 2])
        cls.structure_cubic = bulk("Al", cubic=True).repeat([2, 2, 2])
        cls.structure_skewed_mix = Atoms(
            symbols=["Al", "Al", "Al", "Al", "Au", "Au"],
            positions=[
                [-1.25120847, 3.13757959, 1.09837453],
                [3.23128782, 0.98516899, 3.33835018],
                [1.77212851, 1.69333354, 1.10604864],
                [0.20795084, 2.42941504, 3.33067607],
                [4.6655973, 0.31115683, 1.11420958],
                [-2.68551794, 3.81159175, 3.32251513],
            ],
            cell=[
                [5.3322323737169475, -0.0016906521100747, 8.4534718925e-06],
                [-3.3521530195865985, 4.14672704356616, -0.0207341535846293],
                [0.0, -0.0222878092490574, 4.457450407979247],
            ],
        )

    def test_get_species_symbols(self):
        self.assertEqual(get_species_symbols(structure=self.structure_cubic), ["Al"])

    def test_get_structure_indices(self):
        indicies = get_structure_indices(structure=self.structure_cubic)
        self.assertEqual(len(indicies), len(self.structure_cubic))
        self.assertEqual(len(set(indicies)), 1)
        self.assertEqual(set(indicies), {0})

    def test_cell_is_skewed(self):
        self.assertTrue(cell_is_skewed(cell=self.structure_skewed.cell))
        self.assertFalse(cell_is_skewed(cell=self.structure_cubic.cell))

    def test_get_lammps_indicies_from_ase_structure(self):
        indicies = get_lammps_indicies_from_ase_structure(
            structure=self.structure_cubic, el_eam_lst=["Al", "H"]
        )
        self.assertEqual(len(indicies), len(self.structure_cubic))
        self.assertEqual(len(set(indicies)), 1)
        self.assertEqual(set(indicies), {1})

    def test_unfolding_prism_cubic(self):
        prism = Prism(self.structure_cubic.cell.array)
        self.assertTrue(
            np.all(np.isclose(prism.get_lammps_prism(), [8.1, 8.1, 8.1, 0.0, 0.0, 0.0]))
        )
        self.assertTrue(
            np.all(
                np.isclose(
                    prism.vector_to_lammps([[1.0, 1.0, 1.0]]),
                    np.array([1.0, 1.0, 1.0]),
                )
            )
        )

    def test_unfolding_prism_skewed(self):
        prism = Prism(self.structure_skewed.cell.array)
        self.assertTrue(
            np.all(
                np.isclose(
                    prism.get_lammps_prism(),
                    [
                        5.7275649276,
                        4.9602167291,
                        4.6765371804,
                        2.8637824638,
                        2.8637824638,
                        1.6534055764,
                    ],
                )
            )
        )
        self.assertTrue(
            np.all(
                np.isclose(
                    prism.vector_to_lammps([[1.0, 1.0, 1.0]]),
                    np.array([1.41421356, 0.81649658, 0.57735027]),
                )
            )
        )

    def test_folding(self):
        prism = Prism(self.structure_skewed_mix.cell.array)
        xhi, yhi, zhi, xy, xz, yz = prism.get_lammps_prism()
        cell_new = [[xhi, 0, 0], [xy, yhi, 0], [xz, yz, zhi]]
        cell_old = prism.vector_to_ase(cell_new)
        self.assertTrue(
            np.all(np.isclose(self.structure_skewed_mix.cell.array, cell_old))
        )


class TestUntestedASEHelperFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure_cubic = bulk("Al", cubic=True).repeat([2, 2, 2])
        cls.el_eam_lst = ["Al", "H"]

    def test_get_species_indices_dict(self):
        el_dict = get_species_indices_dict(structure=self.structure_cubic)
        self.assertEqual(el_dict, {"Al": 0})

    def test_get_lammps_indicies_from_ase_indices(self):
        indices = get_structure_indices(structure=self.structure_cubic)
        lammps_indices = get_lammps_indicies_from_ase_indices(
            indices=indices,
            structure=self.structure_cubic,
            el_eam_lst=self.el_eam_lst,
        )
        self.assertEqual(len(lammps_indices), len(self.structure_cubic))
        self.assertEqual(len(set(lammps_indices)), 1)
        self.assertEqual(set(lammps_indices), {1})

    def test_get_fixed_atom_boolean_vector(self):
        structure = bulk("Cu", cubic=True)
        structure.symbols[2:] = "Al"
        c1 = FixAtoms(indices=[atom.index for atom in structure if atom.symbol == "Cu"])
        c2 = FixedPlane(
            [atom.index for atom in structure if atom.symbol == "Al"],
            [1, 0, 0],
        )
        structure.set_constraint([c1, c2])
        fixed_atom_vector = get_fixed_atom_boolean_vector(structure=structure)
        self.assertTrue(np.all(fixed_atom_vector[0] == [True, True, True]))
        self.assertTrue(np.all(fixed_atom_vector[1] == [True, True, True]))
        self.assertTrue(np.all(fixed_atom_vector[2] == [True, False, False]))
        self.assertTrue(np.all(fixed_atom_vector[3] == [True, False, False]))


class TestConstraints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        structure = bulk("Cu", cubic=True)
        structure.symbols[2:] = "Al"
        cls.structure = structure

    def test_selective_dynamics_mixed_calcmd_x(self):
        atoms = self.structure.copy()
        c1 = FixAtoms(indices=[atom.index for atom in atoms if atom.symbol == "Cu"])
        c2 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [1, 0, 0],
        )
        atoms.set_constraint([c1, c2])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 6)
        self.assertTrue(control_dict["group constraintxyz"], "id 1 2")
        self.assertTrue(
            control_dict["fix constraintxyz"], "constraintxyz setforce 0.0 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintxyz"], "set 0.0 0.0 0.0")
        self.assertTrue(control_dict["group constraintx"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintx"], "constraintx setforce NULL NULL 0.0"
        )
        self.assertTrue(control_dict["velocity constraintx"], "set NULL NULL 0.0")

    def test_selective_dynamics_mixed_calcmd_y(self):
        atoms = self.structure.copy()
        c1 = FixAtoms(indices=[atom.index for atom in atoms if atom.symbol == "Cu"])
        c2 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [0, 1, 0],
        )
        atoms.set_constraint([c1, c2])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 6)
        self.assertTrue(control_dict["group constraintxyz"], "id 1 2")
        self.assertTrue(
            control_dict["fix constraintxyz"], "constraintxyz setforce 0.0 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintxyz"], "set 0.0 0.0 0.0")
        self.assertTrue(control_dict["group constrainty"], "id 3 4")
        self.assertTrue(
            control_dict["fix constrainty"], "constrainty setforce NULL 0.0 NULL"
        )
        self.assertTrue(control_dict["velocity constrainty"], "set NULL 0.0 NULL")

    def test_selective_dynamics_mixed_calcmd_z(self):
        atoms = self.structure.copy()
        c1 = FixAtoms(indices=[atom.index for atom in atoms if atom.symbol == "Cu"])
        c2 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [0, 0, 1],
        )
        atoms.set_constraint([c1, c2])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 6)
        self.assertTrue(control_dict["group constraintxyz"], "id 1 2")
        self.assertTrue(
            control_dict["fix constraintxyz"], "constraintxyz setforce 0.0 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintxyz"], "set 0.0 0.0 0.0")
        self.assertTrue(control_dict["group constraintz"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintz"], "constraintz setforce NULL NULL 0.0"
        )
        self.assertTrue(control_dict["velocity constraintz"], "set NULL NULL 0.0")

    def test_selective_dynamics_calcmd_xy(self):
        atoms = self.structure.copy()
        c1 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [1, 1, 0],
        )
        atoms.set_constraint([c1])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 3)
        self.assertTrue(control_dict["group constraintxy"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintxy"], "constraintxy setforce NULL 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintxy"], "set NULL 0.0 0.0")

    def test_selective_dynamics_calcmd_xz(self):
        atoms = self.structure.copy()
        c1 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [1, 0, 1],
        )
        atoms.set_constraint([c1])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 3)
        self.assertTrue(control_dict["group constraintxz"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintxz"], "constraintxz setforce NULL 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintxz"], "set NULL 0.0 0.0")

    def test_selective_dynamics_calcmd_yz(self):
        atoms = self.structure.copy()
        c1 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [0, 1, 1],
        )
        atoms.set_constraint([c1])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=True)
        self.assertEqual(len(control_dict), 3)
        self.assertTrue(control_dict["group constraintyz"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintyz"], "constraintyz setforce NULL 0.0 0.0"
        )
        self.assertTrue(control_dict["velocity constraintyz"], "set NULL 0.0 0.0")

    def test_selective_dynamics_mixed_x(self):
        atoms = self.structure.copy()
        c1 = FixAtoms(indices=[atom.index for atom in atoms if atom.symbol == "Cu"])
        c2 = FixedPlane(
            [atom.index for atom in atoms if atom.symbol == "Al"],
            [1, 0, 0],
        )
        atoms.set_constraint([c1, c2])
        control_dict = set_selective_dynamics(structure=atoms, calc_md=False)
        self.assertEqual(len(control_dict), 4)
        self.assertTrue(control_dict["group constraintxyz"], "id 1 2")
        self.assertTrue(
            control_dict["fix constraintxyz"], "constraintxyz setforce 0.0 0.0 0.0"
        )
        self.assertTrue(control_dict["group constraintx"], "id 3 4")
        self.assertTrue(
            control_dict["fix constraintx"], "constraintx setforce 0.0 NULL NULL"
        )

    def test_selective_dynamics_single_fix(self):
        atoms = self.structure.copy()
        c1 = FixAtoms(indices=[atom.index for atom in atoms if atom.symbol == "Cu"])
        atoms.set_constraint(c1)
        control_dict = set_selective_dynamics(structure=atoms, calc_md=False)
        self.assertEqual(len(control_dict), 2)
        self.assertTrue(control_dict["group constraintxyz"], "id 1 2")
        self.assertTrue(
            control_dict["fix constraintxyz"], "constraintxyz setforce 0.0 0.0 0.0"
        )

    def test_selective_dynamics_errors(self):
        atoms = self.structure.copy()
        atoms.set_constraint(FixCom())
        with self.assertRaises(ValueError):
            set_selective_dynamics(structure=atoms, calc_md=False)

    def test_selective_dynamics_wrong_plane(self):
        atoms = self.structure.copy()
        atoms.set_constraint(
            FixedPlane(
                [atom.index for atom in atoms if atom.symbol == "Al"],
                [2, 1, 0],
            )
        )
        with self.assertRaises(ValueError):
            set_selective_dynamics(structure=atoms, calc_md=False)


class TestBinary(unittest.TestCase):
    def setUp(self):
        self.result = [-0.04678345, -0.04342932, -0.96708929, -2.625]
        bulk_al = bulk("Al", a=4.0, cubic=True).repeat([2, 2, 2])
        bulk_au = bulk("Au", a=4.0, cubic=True).repeat([2, 2, 2])
        bulk_mix = bulk("Al", a=4.0, cubic=True).repeat([2, 2, 2])
        bulk_al_small = bulk("Al")
        chemical_symbol_lst = np.array(bulk_mix.get_chemical_symbols())
        chemical_symbol_lst[: int(len(chemical_symbol_lst) / 2) - 1] = "Au"
        bulk_mix.set_chemical_symbols(chemical_symbol_lst)
        self.structure_lst = [bulk_al, bulk_al_small, bulk_mix, bulk_au]

    @staticmethod
    def setup_job(lmp_instance):
        lmp_instance.interactive_lib_command("pair_style lj/cut 6.0")
        lmp_instance.interactive_lib_command("pair_coeff 1 1 1.0 1.0 4.0")
        lmp_instance.interactive_lib_command("pair_coeff 1 2 1.0 1.5 4.0")
        lmp_instance.interactive_lib_command("pair_coeff 2 2 1.0 2.0 4.0")
        lmp_instance.interactive_lib_command(
            command="thermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol"
        )
        lmp_instance.interactive_lib_command(
            command="thermo_modify format float %20.15g"
        )

    def test_individual_calculation(self):
        energy_lst = []
        for structure in self.structure_lst:
            lmp = LammpsASELibrary(
                working_directory=None,
                hostname_localhost=True,
                cores=1,
                comm=None,
                logger=logging.getLogger("TestStaticLogger"),
                log_file=None,
                library=LammpsLibrary(cores=2),
                disable_log_file=True,
            )
            lmp.interactive_structure_setter(
                structure=structure,
                units="lj",
                dimension=3,
                boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
                atom_style="atomic",
                el_eam_lst=["Al", "Au"],
                calc_md=False,
            )
            self.setup_job(lmp_instance=lmp)
            lmp.interactive_lib_command("run 0")
            energy_lst.append(lmp.interactive_energy_pot_getter())
        self.assertTrue(np.allclose(self.result, energy_lst))

    def test_interactive_calculation(self):
        energy_lst = []
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=None,
            library=LammpsLibrary(cores=2),
            disable_log_file=True,
        )
        for structure in self.structure_lst:
            lmp.interactive_structure_setter(
                structure=structure,
                units="lj",
                dimension=3,
                boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
                atom_style="atomic",
                el_eam_lst=["Al", "Au"],
                calc_md=False,
            )
            self.setup_job(lmp_instance=lmp)
            lmp.interactive_lib_command("run 0")
            energy_lst.append(lmp.interactive_energy_pot_getter())
        self.assertTrue(np.allclose(self.result, energy_lst))

    def test_interactive_calculation_inverse(self):
        energy_lst = []
        lmp = LammpsASELibrary(
            working_directory=None,
            hostname_localhost=True,
            cores=1,
            comm=None,
            logger=logging.getLogger("TestStaticLogger"),
            log_file=None,
            library=LammpsLibrary(cores=2),
            disable_log_file=True,
        )
        for structure in self.structure_lst[::-1]:
            lmp.interactive_structure_setter(
                structure=structure,
                units="lj",
                dimension=3,
                boundary=" ".join(["p" if coord else "f" for coord in structure.pbc]),
                atom_style="atomic",
                el_eam_lst=["Al", "Au"],
                calc_md=False,
            )
            self.setup_job(lmp_instance=lmp)
            lmp.interactive_lib_command("run 0")
            energy_lst.append(lmp.interactive_energy_pot_getter())
        self.assertTrue(np.allclose(self.result, energy_lst[::-1]))
