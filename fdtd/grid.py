""" The FDTD Grid

The grid is the core of the FDTD Library. It is where everything comes
together and where the biggest part of the calculations are done.

"""

## Imports

# standard library
import os
from os import path, makedirs, chdir, remove
from subprocess import check_call, CalledProcessError
from glob import glob
from datetime import datetime

# 3rd party
from tqdm import tqdm
from numpy import savez

# typing
from .typing_ import Tuple, Number, Tensorlike

# relative
from .backend import backend as bd
from . import constants as const

## Functions
def curl_E(E: Tensorlike) -> Tensorlike:
    """Transforms an E-type field into an H-type field by performing a curl
    operation

    Args:
        E: Electric field to take the curl of (E-type field located on the
           edges of the grid cell [integer gridpoints])

    Returns:
        The curl of E (H-type field located on the faces of the grid [half-integer grid points])
    """
    curl = bd.zeros(E.shape,dtype=E.dtype)

    curl[:, :-1, :, 0] += E[:, 1:, :, 2] - E[:, :-1, :, 2]
    curl[:, :, :-1, 0] -= E[:, :, 1:, 1] - E[:, :, :-1, 1]

    curl[:, :, :-1, 1] += E[:, :, 1:, 0] - E[:, :, :-1, 0]
    curl[:-1, :, :, 1] -= E[1:, :, :, 2] - E[:-1, :, :, 2]

    curl[:-1, :, :, 2] += E[1:, :, :, 1] - E[:-1, :, :, 1]
    curl[:, :-1, :, 2] -= E[:, 1:, :, 0] - E[:, :-1, :, 0]

    return curl


def curl_H(H: Tensorlike) -> Tensorlike:
    """Transforms an H-type field into an E-type field by performing a curl
    operation

    Args:
        H: Magnetic field to take the curl of (H-type field located on half-integer grid points)

    Returns:
        The curl of H (E-type field located on the edges of the grid [integer grid points])

    """
    curl = bd.zeros(H.shape,dtype=H.dtype)

    curl[:, 1:, :, 0] += H[:, 1:, :, 2] - H[:, :-1, :, 2]
    curl[:, :, 1:, 0] -= H[:, :, 1:, 1] - H[:, :, :-1, 1]

    curl[:, :, 1:, 1] += H[:, :, 1:, 0] - H[:, :, :-1, 0]
    curl[1:, :, :, 1] -= H[1:, :, :, 2] - H[:-1, :, :, 2]

    curl[1:, :, :, 2] += H[1:, :, :, 1] - H[:-1, :, :, 1]
    curl[:, 1:, :, 2] -= H[:, 1:, :, 0] - H[:, :-1, :, 0]

    return curl


## FDTD Grid Class
class Grid:
    """The FDTD Grid

    The grid is the core of the FDTD Library. It is where everything comes
    together and where the biggest part of the calculations are done.

    """
    from .visualization import visualize

    def __init__(self, shape: Tuple[Number, Number, Number], grid_spacing:
        float=1.55e-07, permittivity: float=1.0, permeability: float=1.0,
        courant_number: float=None):
        """
        Args:
            shape: shape of the FDTD grid.
            grid_spacing: distance between the grid cells.
            permittivity: the relative permittivity of the background.
            permeability: the relative permeability of the background.
            courant_number: the courant number of the FDTD simulation.
                Defaults to the inverse of the square root of the number of
                dimensions > 1 (optimal value). The timestep of the simulation
                will be derived from this number using the CFL-condition.
        """
        # Validate and store shape
        self._shape = self._handle_tuple(shape)
        
        # Store grid parameters
        self.grid_spacing = grid_spacing
        self.permittivity = permittivity
        self.permeability = permeability
        
        # Calculate timestep using CFL condition
        # dt = courant_number * dx / c, where c = 1/sqrt(epsilon*mu)
        if courant_number is None:
            # Default optimal value: 1/sqrt(dimensions) for stability
            courant_number = 1.0 / (len([s for s in self._shape if s > 1]) ** 0.5)
        self.courant_number = courant_number
        # c = 1/sqrt(epsilon_0 * mu_0) = speed of light in vacuum
        # dt = S * dx / c, where S is the courant number
        self.dt = self.courant_number * self.grid_spacing / const.c
        
        # Initialize fields (E-field and H-field)
        # E-field is on edges (integer grid points), H-field is on faces (half-integer)
        self.E = bd.zeros(self._shape + (3,), dtype=bd.float64)
        self.H = bd.zeros(self._shape + (3,), dtype=bd.float64)
        
        # Simulation time tracking
        self._time_step = 0
        self._time_passed = 0.0
        
        # Storage for components
        self.sources = {}
        self.boundaries = {}
        self.detectors = {}
        self.objects = {}
        
        # Simulation folder path (for saving data)
        self.sim_name = None
        self.sim_path = None

    def _handle_distance(self, distance: Number) -> int:
        """transform a distance to an integer number of gridpoints"""
        return int(distance / self.grid_spacing)

    def _handle_time(self, time: Number) -> int:
        """transform a time value to an integer number of timesteps"""
        return int(time / self.dt)

    def _handle_tuple(self, shape: Tuple[Number, Number, Number]) -> Tuple[int, int, int]:
        """validate the grid shape and transform to a length-3 tuple of ints"""
        if len(shape) != 3:
            raise ValueError("Shape must be a tuple of 3 integers")
        return tuple(int(s) for s in shape)

    def _handle_slice(self, s: slice) -> slice:
        """validate the slice and transform possibly float values to ints"""
        start = int(s.start) if s.start is not None else None
        stop = int(s.stop) if s.stop is not None else None
        step = int(s.step) if s.step is not None else None
        return slice(start, stop, step)

    def _handle_single_key(self, key):
        """transform a single index key to a slice or list"""
        if isinstance(key, int):
            return key
        elif isinstance(key, float):
            return int(key)
        elif isinstance(key, slice):
            return self._handle_slice(key)
        elif isinstance(key, (list, tuple)):
            return type(key)(self._handle_single_key(k) for k in key)
        else:
            raise TypeError(f"Invalid key type: {type(key)}")

    @property
    def x(self) -> int:
        """get the number of grid cells in the x-direction"""
        return self._shape[0]

    @property
    def y(self) -> int:
        """get the number of grid cells in the y-direction"""
        return self._shape[1]

    @property
    def z(self) -> int:
        """get the number of grid cells in the y-direction"""
        return self._shape[2]

    @property
    def shape(self) -> Tuple[int, int, int]:
        """get the shape of the FDTD grid"""
        return self._shape

    @property
    def time_passed(self) -> float:
        """get the total time passed"""
        return self._time_passed

    def run(self, total_time: Number, progress_bar: bool=True):
        """run an FDTD simulation.

        Args:
            total_time: the total time for the simulation to run.
            progress_bar: choose to show a progress bar during
                simulation

        """
        total_steps = self._handle_time(total_time)
        
        if progress_bar:
            iterator = tqdm(range(total_steps), desc="FDTD Simulation")
        else:
            iterator = range(total_steps)
        
        for _ in iterator:
            self.step()

    def step(self):
        """do a single FDTD step by first updating the electric field and then
        updating the magnetic field
        """
        self.update_E()
        self.update_H()
        self._time_step += 1
        self._time_passed += self.dt

    def update_E(self):
        """update the electric field by using the curl of the magnetic field"""
        # Apply sources first (they inject field values)
        for source in self.sources.values():
            source.apply(self)
        
        # Update E field: E += (dt/epsilon) * curl(H)
        curl_H_result = curl_H(self.H)
        # The update equation includes 1/epsilon factor
        self.E += (self.dt / self.permittivity) * curl_H_result
        
        # Apply boundaries
        for boundary in self.boundaries.values():
            boundary.apply_E(self)

    def update_H(self):
        """update the magnetic field by using the curl of the electric field"""
        # Update H field: H -= (dt/mu) * curl(E)
        curl_E_result = curl_E(self.E)
        # The update equation includes 1/mu factor
        self.H -= (self.dt / self.permeability) * curl_E_result
        
        # Apply boundaries
        for boundary in self.boundaries.values():
            boundary.apply_H(self)

    def reset(self):
        """reset the grid by setting all fields to zero"""
        self.E = bd.zeros(self._shape + (3,), dtype=bd.float64)
        self.H = bd.zeros(self._shape + (3,), dtype=bd.float64)
        self._time_step = 0
        self._time_passed = 0.0
        
        # Reset detectors
        for detector in self.detectors.values():
            if hasattr(detector, 'reset'):
                detector.reset()

    def add_source(self, name, source):
        """add a source to the grid"""
        self.sources[name] = source

    def add_boundary(self, name, boundary):
        """add a boundary to the grid"""
        self.boundaries[name] = boundary

    def add_detector(self, name, detector):
        """add a detector to the grid"""
        self.detectors[name] = detector

    def add_object(self, name, obj):
        """add an object to the grid"""
        self.objects[name] = obj

    def promote_dtypes_to_complex(self):
        """promote dtypes to complex"""
        if self.E.dtype in [bd.float64, bd.float32]:
            self.E = bd.cast(self.E, bd.complex128)
        if self.H.dtype in [bd.float64, bd.float32]:
            self.H = bd.cast(self.H, bd.complex128)

    def __setitem__(self, key, attr):
        """set an item on the grid"""
        if isinstance(key, tuple) and len(key) == 2:
            grid_key, field_key = key
            # Transform the grid key
            grid_key = self._handle_single_key(grid_key)
            
            if field_key == 'E':
                self.E[grid_key] = attr
            elif field_key == 'H':
                self.H[grid_key] = attr
            else:
                raise KeyError(f"Unknown field: {field_key}")
        else:
            raise KeyError("Key must be a tuple of (grid_key, field_key)")

    def __repr__(self):
        """string representation of the grid"""
        return f"Grid(shape={self.shape}, grid_spacing={self.grid_spacing})"

    def __str__(self):
        """string representation of the grid

        lists all the components and their locations in the grid.
        """
        lines = [
            f"FDTD Grid",
            f"Shape: {self.shape}",
            f"Grid spacing: {self.grid_spacing}",
            f"Time step: {self.dt}",
            f"Time passed: {self.time_passed}",
            f" Courant number: {self.courant_number}",
            f" Permittivity: {self.permittivity}",
            f" Permeability: {self.permeability}",
            f"",
            f"Sources: {list(self.sources.keys())}",
            f"Boundaries: {list(self.boundaries.keys())}",
            f"Detectors: {list(self.detectors.keys())}",
            f"Objects: {list(self.objects.keys())}",
        ]
        return "\n".join(lines)

    def save_simulation(self, sim_name=None):
        """
        Creates a folder and initializes environment to store simulation or related details.
        saveSimulation() needs to be run before running any function that stores data (generate_video(), save_data()).

        Parameters:-
            (optional) sim_name (string): Preferred name for simulation
        """
        if sim_name is None:
            sim_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.sim_name = sim_name
        self.sim_path = path.join("simulations", sim_name)
        makedirs(self.sim_path, exist_ok=True)

    def generate_video(self, delete_frames=False):
        """Compiles frames into a video

        These framed should be saved through ``fdtd.Grid.visualize(save=True)`` while having ``fdtd.Grid.save_simulation()`` enabled.

        Args:
            delete_frames (optional, bool): delete stored frames after conversion to video.

        Returns:
            the filename of the generated video.

        Note:
            this function requires ``ffmpeg`` to be available in your path.
        """
        if self.sim_path is None:
            raise RuntimeError("save_simulation() must be called before generate_video()")
        
        # Find all frame files
        frames = sorted(glob(path.join(self.sim_path, "frame_*.png")))
        if not frames:
            raise RuntimeError("No frames found")
        
        # Output video file
        video_filename = path.join(self.sim_path, "video.mp4")
        
        try:
            check_call([
                "ffmpeg", "-y", "-framerate", "30", "-i",
                path.join(self.sim_path, "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                video_filename
            ])
        except CalledProcessError as e:
            raise RuntimeError("ffmpeg failed") from e
        
        if delete_frames:
            for frame in frames:
                remove(frame)
        
        return video_filename

    def save_data(self):
        """
        Saves readings from all detectors in the grid into a numpy zip file. Each detector is stored in separate arrays. Electric and magnetic field field readings of each detector are also stored separately with suffix " (E)" and " (H)" (Example: ['detector0 (E)', 'detector0 (H)']). Therefore, the numpy zip file contains arrays twice the number of detectors.
        REQUIRES 'fdtd.Grid.save_simulation()' to be run before this function.

        Parameters: None
        """
        if self.sim_path is None:
            raise RuntimeError("save_simulation() must be called before save_data()")
        
        # Collect data from all detectors
        data = {}
        for name, detector in self.detectors.items():
            if hasattr(detector, 'get_data'):
                detector_data = detector.get_data()
                if 'E' in detector_data:
                    data[f"{name} (E)"] = detector_data['E']
                if 'H' in detector_data:
                    data[f"{name} (H)"] = detector_data['H']
        
        if data:
            output_file = path.join(self.sim_path, "detectors.npz")
            savez(output_file, **data)
