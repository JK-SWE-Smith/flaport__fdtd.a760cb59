""" Boundaries for the FDTD Grid.

Available Boundaries:

 - PeriodicBoundary
 - PML

"""
## Imports

# typing
from .typing_ import Tensorlike, ListOrSlice, IntOrSlice

# relative
from .grid import Grid
from .backend import backend as bd

## Boundary Conditions [base class]
class Boundary:
    """ an FDTD Boundary [base class] """

    def __init__(self, name: str = None):
        """ Create a boundary

        Args:
            name: name of the boundary
        """
        self.grid = None  # will be registered later
        self.name = name

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """ Register a grid to the boundary

        Args:
            grid: the grid to register the boundary to
            x: the x-location of the boundary
            y: the y-location of the boundary
            z: the z-location of the boundary

        Note:
            This is a helper method. To register the boundary to the grid,
            index the grid and assign to it:
            grid[0,:,:] = Boundary(name="boundary_name")
        """
        self.grid = grid
        self.grid.boundaries.append(self)
        self.x = self._handle_slice(x)
        self.y = self._handle_slice(y)
        self.z = self._handle_slice(z)

        #Put into unique_name_check function?
        if self.name is not None:
            if not hasattr(grid, self.name):
                setattr(grid, self.name, self)
            else:
                raise ValueError(
                    f"The grid already has an attribute with name {self.name}"
                )

    def _handle_slice(self, s: ListOrSlice) -> IntOrSlice:
        if isinstance(s, list):
            if len(s) > 1:
                raise ValueError(
                    "Use slices or single numbers to index the grid for a boundary"
                )
            return s[0]
        if isinstance(s, slice):
            if (
                s.start is not None
                and s.stop is not None
                and (s.start == s.stop or abs(s.start - s.stop) == 1)
            ):
                return s.start
            return s
        raise ValueError("Invalid grid indexing used for boundary")

    def update_phi_E(self):
        """ Update convolution [phi_E]

        Note:
            this method is called *before* the electric field is updated
        """

    def update_phi_H(self):
        """ Update convolution [phi_H]

        Note:
            this method is called *before* the magnetic field is updated
        """

    def update_E(self):
        """ Update electric field of the grid

        Note:
            this method is called *after* the grid fields are updated
        """

    def update_H(self):
        """ Update magnetic field of the grid

        Note:
            this method is called *after* the grid fields are updated
        """
    def promote_dtypes_to_complex(self):
        self.phi_E = bd.complex(self.phi_E)
        self.phi_H = bd.complex(self.phi_H)

        self.psi_Ex = bd.complex(self.psi_Ex)
        self.psi_Ey = bd.complex(self.psi_Ey)
        self.psi_Ez = bd.complex(self.psi_Ez)
        
        self.psi_Hx = bd.complex(self.psi_Hx)
        self.psi_Hy = bd.complex(self.psi_Hy)
        self.psi_Hz = bd.complex(self.psi_Hz)

    def __repr__(self):
        return f"PML(name={repr(self.name)})"

    def __str__(self):
        s = "    " + repr(self) + "\n"

        def _handle_slice(s):
            return (
                str(s)
                .replace("slice(", "")
                .replace(")", "")
                .replace(", ", ":")
                .replace("None", "")
            )

        x = _handle_slice(self.x)
        y = _handle_slice(self.y)
        z = _handle_slice(self.z)
        s += f"        @ x={x}, y={y}, z={z}".replace(":,", ",")
        if s[-1] == ":":
            s = s[:-1]
        return s + "\n"


## Periodic Boundaries
class PeriodicBoundary(Boundary):
    """ An FDTD Periodic Boundary

    Note:
        Registering a periodic boundary to the grid will change the periodic
        boundary in one of its subclasses: ``_PeriodicBoundaryX``,
        ``_PeriodicBoundaryY`` or ``_PeriodicBoundaryY``, depending on the
        position in the grid.
    """

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        super()._register_grid(grid=grid, x=x, y=y, z=z)

        if self.x == 0 or self.x == -1:
            self.__class__ = _PeriodicBoundaryX  # subclass of PeriodicBoundary
            if hasattr(grid, "_xlow_boundary") or hasattr(grid, "_xhigh_boundary"):
                raise AttributeError("grid already has an xlow/xhigh boundary!")
            setattr(grid, "_xlow_boundary", self)
            setattr(grid, "_xhigh_boundary", self)
        elif self.y == 0 or self.y == -1:
            self.__class__ = _PeriodicBoundaryY  # subclass of PeriodicBoundary
            if hasattr(grid, "_ylow_boundary") or hasattr(grid, "_yhigh_boundary"):
                raise AttributeError("grid already has an ylow/yhigh boundary!")
            setattr(grid, "_ylow_boundary", self)
            setattr(grid, "_yhigh_boundary", self)
        elif self.z == 0 or self.z == -1:
            self.__class__ = _PeriodicBoundaryZ  # subclass of PeriodicBoundary
            if hasattr(grid, "_zlow_boundary") or hasattr(grid, "_zhigh_boundary"):
                raise AttributeError("grid already has an zlow/zhigh boundary!")
            setattr(grid, "_zlow_boundary", self)
            setattr(grid, "_zhigh_boundary", self)
        else:
            raise IndexError(
                "A periodic boundary should be placed at the boundary of the "
                "grid using a single index (either 0 or -1)"
            )


# Periodic Boundaries in the X-direction
class _PeriodicBoundaryX(PeriodicBoundary):
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        X-direction apply """
        self.grid.E[0, :, :, :] = self.grid.E[-1, :, :, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        X-directions apply """
        self.grid.H[-1, :, :, :] = self.grid.H[0, :, :, :]


# Periodic Boundaries in the Y-direction
class _PeriodicBoundaryY(PeriodicBoundary):
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        Y-direction apply """
        self.grid.E[:, 0, :, :] = self.grid.E[:, -1, :, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        Y-direction apply """
        self.grid.H[:, -1, :, :] = self.grid.H[:, 0, :, :]


# Periodic Boundaries in the Z-direction
class _PeriodicBoundaryZ(PeriodicBoundary):
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        Z-direction apply """
        self.grid.E[:, :, 0, :] = self.grid.E[:, :, -1, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        Z-direction apply """
        self.grid.H[:, :, -1, :] = self.grid.H[:, :, 0, :]


## Perfectly Matched Layer (PML)


class PML(Boundary):
    """ A perfectly matched layer (PML)

    a PML is an impedence-matched area at the boundary of the grid for which
    all fields incident perpendicular to the area are absorbed without
    reflection.

    Note:
        Registering a PML to the grid will monkeypatch the PML to become one of
        its subclasses: ``_PMLXlow``, ``_PMLYlow`` or ``_PMLZlow``,
        ``_PMLXhigh``, ``_PMLYhigh``, ``_PMLZhigh`` depending on the position
        in the grid.
    """

    def __init__(self, a: float=1e-08, name: str=None):
        """ Perfectly Matched Layer

        Args:
            a: stability parameter
            name: name of the PML
        """
        super().__init__(name=name)
        self.a = a
        self.thickness = None
        
        # PML parameters (to be calculated)
        self.kappaE = None
        self.kappaH = None
        self.sigmaE = None
        self.sigmaH = None
        
        # Auxiliary fields for split-field PML
        self.psi_Ex = None
        self.psi_Ey = None
        self.psi_Ez = None
        self.psi_Hx = None
        self.psi_Hy = None
        self.psi_Hz = None
        
        # Convolution terms
        self.phi_E = None
        self.phi_H = None

    def _set_locations(self):
        """ helper function

        sets:
            self.loc: the location of the PML
            self.locx: the location of the PML (only x coordinates)
            self.locy: the location of the PML (only y coordinates)
            self.locz: the location of the PML (only z coordinates)
        """
        # Default implementation - will be overridden by subclasses
        pass

    def _set_shape(self):
        """ helper function

        sets:
            self.shape: the shape of the PML
        """
        # Default implementation - will be overridden by subclasses
        pass

    def _set_sigmaE(self):
        """ helper function

        sets:
            self.sigmaE: the electric conductivity (responsible for the absorption) of
                the PML
        """
        # Default implementation - will be overridden by subclasses
        pass

    def _set_sigmaH(self):
        """ helper function

        sets:
            self.sigmaH: the magnetic conductivity (responsible for the absorption) of
                the PML
        """
        # Default implementation - will be overridden by subclasses
        pass

    def _sigma(self, vect: Tensorlike):
        """ create a cubicly increasing profile for the conductivity """
        # Cubic increasing profile: sigma = sigma_max * (position/thickness)^3
        # Using normalized position from 0 to 1
        return self.sigma_max * (vect / self.thickness) ** 3

    def _register_grid(self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z:
        ListOrSlice):
        """ Register a PML to the grid and determine its position """
        # First call parent _register_grid
        super()._register_grid(grid=grid, x=x, y=y, z=z)
        
        # Determine which subclass to use based on position
        if self.x == 0 or self.x == -1:
            self.__class__ = _PMLXlow if self.x == 0 else _PMLXhigh
            if hasattr(grid, "_xlow_boundary") or hasattr(grid, "_xhigh_boundary"):
                raise AttributeError("grid already has an xlow/xhigh PML!")
            setattr(grid, "_xlow_boundary", self)
            setattr(grid, "_xhigh_boundary", self)
        elif self.y == 0 or self.y == -1:
            self.__class__ = _PMLYlow if self.y == 0 else _PMLYhigh
            if hasattr(grid, "_ylow_boundary") or hasattr(grid, "_yhigh_boundary"):
                raise AttributeError("grid already has an ylow/yhigh PML!")
            setattr(grid, "_ylow_boundary", self)
            setattr(grid, "_yhigh_boundary", self)
        elif self.z == 0 or self.z == -1:
            self.__class__ = _PMLZlow if self.z == 0 else _PMLZhigh
            if hasattr(grid, "_zlow_boundary") or hasattr(grid, "_zhigh_boundary"):
                raise AttributeError("grid already has an zlow/zhigh PML!")
            setattr(grid, "_zlow_boundary", self)
            setattr(grid, "_zhigh_boundary", self)
        else:
            raise IndexError(
                "A PML should be placed at the boundary of the "
                "grid using a single index (either 0 or -1)"
            )

    def _handle_slice(self, s: ListOrSlice) -> slice:
        """ Handle slice conversion for PML """
        if isinstance(s, list):
            if len(s) > 1:
                raise ValueError(
                    "Use slices or single numbers to index the grid for a boundary"
                )
            return slice(s[0], s[0] + 1) if isinstance(s[0], int) else s[0]
        if isinstance(s, slice):
            if (
                s.start is not None
                and s.stop is not None
                and (s.start == s.stop or abs(s.start - s.stop) == 1)
            ):
                return slice(s.start, s.start + 1) if s.start is not None else slice(None)
            return s
        raise ValueError("Invalid grid indexing used for boundary")

    def _calculate_parameters(self, thickness: int=10):
        """ Calculate the parameters for the PML

        Args:
            thickness=10: The thickness of the PML. The thickness can be specified as
                integer [gridpoints] or as float [meters].
        """
        self.thickness = thickness
        
        # Maximum conductivity (in S/m for electric, S/m for magnetic)
        # Using typical value for PML
        self.sigma_max = 0.8 * (self.a + 1) / (self.a)
        
        # Set up the PML parameters
        self._set_shape()
        self._set_locations()
        self._set_sigmaE()
        self._set_sigmaH()
        
        # Initialize auxiliary fields
        self.psi_Ex = bd.zeros(self.shape + (3,))
        self.psi_Ey = bd.zeros(self.shape + (3,))
        self.psi_Ez = bd.zeros(self.shape + (3,))
        self.psi_Hx = bd.zeros(self.shape + (3,))
        self.psi_Hy = bd.zeros(self.shape + (3,))
        self.psi_Hz = bd.zeros(self.shape + (3,))
        
        # Initialize convolution terms
        self.phi_E = bd.zeros(self.shape + (3,))
        self.phi_H = bd.zeros(self.shape + (3,))

    def update_E(self):
        """ Update electric field of the grid

        Note:
            this method is called *after* the electric field is updated
        """
        # Get the PML region
        Ex = self.grid.E[self.locx]
        Ey = self.grid.E[self.locy]
        Ez = self.grid.E[self.locz]
        
        # Update E field with PML correction
        # The PML update includes the psi terms
        self.grid.E[self.locx] = Ex - self.sigmaE[:, :, :, 0] * self.psi_Ex / (self.a + self.sigmaE[:, :, :, 0])
        self.grid.E[self.locy] = Ey - self.sigmaE[:, :, :, 1] * self.psi_Ey / (self.a + self.sigmaE[:, :, :, 1])
        self.grid.E[self.locz] = Ez - self.sigmaE[:, :, :, 2] * self.psi_Ez / (self.a + self.sigmaE[:, :, :, 2])

    def update_H(self):
        """ Update magnetic field of the grid

        Note:
            this method is called *after* the magnetic field is updated
        """
        # Get the PML region
        Hx = self.grid.H[self.locx]
        Hy = self.grid.H[self.locy]
        Hz = self.grid.H[self.locz]
        
        # Update H field with PML correction
        self.grid.H[self.locx] = Hx - self.sigmaH[:, :, :, 0] * self.psi_Hx / (self.a + self.sigmaH[:, :, :, 0])
        self.grid.H[self.locy] = Hy - self.sigmaH[:, :, :, 1] * self.psi_Hy / (self.a + self.sigmaH[:, :, :, 1])
        self.grid.H[self.locz] = Hz - self.sigmaH[:, :, :, 2] * self.psi_Hz / (self.a + self.sigmaH[:, :, :, 2])

    def update_phi_E(self):
        """ Update convolution [phi_E]

        Note:
            this method is called *before* the electric field is updated
        """
        # Update the auxiliary fields for E
        # This is the split-field PML formulation
        Ex = self.grid.E[self.locx]
        Ey = self.grid.E[self.locy]
        Ez = self.grid.E[self.locz]
        
        # Update psi fields
        self.psi_Ex = self.a * self.psi_Ex + (self.a + self.sigmaE[:, :, :, 0]) * Ex
        self.psi_Ey = self.a * self.psi_Ey + (self.a + self.sigmaE[:, :, :, 1]) * Ey
        self.psi_Ez = self.a * self.psi_Ez + (self.a + self.sigmaE[:, :, :, 2]) * Ez
        
        # Update phi (convolution term)
        self.phi_E = self.a * self.phi_E + self.sigmaE * bd.stack([Ex, Ey, Ez], axis=-1)

    def update_phi_H(self):
        """ Update convolution [phi_H]

        Note:
            this method is called *before* the magnetic field is updated
        """
        # Update the auxiliary fields for H
        Hx = self.grid.H[self.locx]
        Hy = self.grid.H[self.locy]
        Hz = self.grid.H[self.locz]
        
        # Update psi fields
        self.psi_Hx = self.a * self.psi_Hx + (self.a + self.sigmaH[:, :, :, 0]) * Hx
        self.psi_Hy = self.a * self.psi_Hy + (self.a + self.sigmaH[:, :, :, 1]) * Hy
        self.psi_Hz = self.a * self.psi_Hz + (self.a + self.sigmaH[:, :, :, 2]) * Hz
        
        # Update phi (convolution term)
        self.phi_H = self.a * self.phi_H + self.sigmaH * bd.stack([Hx, Hy, Hz], axis=-1)


class _PMLXlow(PML):
    """ A perfectly matched layer to place where X is low. """

    def _set_locations(self):
        self.loc = (slice(None, self.thickness), slice(None), slice(None), slice(None))
        self.locx = (slice(None, self.thickness), slice(None), slice(None), 0)
        self.locy = (slice(None, self.thickness), slice(None), slice(None), 1)
        self.locz = (slice(None, self.thickness), slice(None), slice(None), 2)

    def _set_shape(self):
        self.shape = (self.thickness, self.grid.Ny, self.grid.Nz)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(self.thickness - 0.5, -0.5, -1.0))
        self.sigmaE = bd.zeros((self.thickness, self.grid.Ny, self.grid.Nz, 3))
        self.sigmaE[:, :, :, 0] = sigma[:, None, None]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(self.thickness - 1.0, 0, -1.0))
        self.sigmaH = bd.zeros((self.thickness, self.grid.Ny, self.grid.Nz, 3))
        self.sigmaH[:-1, :, :, 0] = sigma[:, None, None]


class _PMLXhigh(PML):
    """ A perfectly matched layer to place where X is high. """

    def _set_locations(self):
        self.loc = (slice(-self.thickness, None), slice(None), slice(None), slice(None))
        self.locx = (slice(-self.thickness, None), slice(None), slice(None), 0)
        self.locy = (slice(-self.thickness, None), slice(None), slice(None), 1)
        self.locz = (slice(-self.thickness, None), slice(None), slice(None), 2)

    def _set_shape(self):
        self.shape = (self.thickness, self.grid.Ny, self.grid.Nz)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(0.5, self.thickness + 0.5, 1.0))
        self.sigmaE = bd.zeros((self.thickness, self.grid.Ny, self.grid.Nz, 3))
        self.sigmaE[:, :, :, 0] = sigma[:, None, None]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(1.0, self.thickness, 1.0))
        self.sigmaH = bd.zeros((self.thickness, self.grid.Ny, self.grid.Nz, 3))
        self.sigmaH[:-1, :, :, 0] = sigma[:, None, None]


class _PMLYlow(PML):
    """ A perfectly matched layer to place where Y is low. """

    def _set_locations(self):
        self.loc = (slice(None), slice(None, self.thickness), slice(None))
        self.locx = (slice(None), slice(None, self.thickness), slice(None), 0)
        self.locy = (slice(None), slice(None, self.thickness), slice(None), 1)
        self.locz = (slice(None), slice(None, self.thickness), slice(None), 2)

    def _set_shape(self):
        self.shape = (self.grid.Nx, self.thickness, self.grid.Nz)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(self.thickness - 0.5, -0.5, -1.0))
        self.sigmaE = bd.zeros((self.grid.Nx, self.thickness, self.grid.Nz, 3))
        self.sigmaE[:, :, :, 1] = sigma[None, :, None]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(self.thickness - 1.0, 0, -1.0))
        self.sigmaH = bd.zeros((self.grid.Nx, self.thickness, self.grid.Nz, 3))
        self.sigmaH[:, :-1, :, 1] = sigma[None, :, None]


class _PMLYhigh(PML):
    """ A perfectly matched layer to place where Y is high. """

    def _set_locations(self):
        self.loc = (slice(None), slice(-self.thickness, None), slice(None), slice(None))
        self.locx = (slice(None), slice(-self.thickness, None), slice(None), 0)
        self.locy = (slice(None), slice(-self.thickness, None), slice(None), 1)
        self.locz = (slice(None), slice(-self.thickness, None), slice(None), 2)

    def _set_shape(self):
        self.shape = (self.grid.Nx, self.thickness, self.grid.Nz)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(0.5, self.thickness + 0.5, 1.0))
        self.sigmaE = bd.zeros((self.grid.Nx, self.thickness, self.grid.Nz, 3))
        self.sigmaE[:, :, :, 1] = sigma[None, :, None]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(1.0, self.thickness, 1.0))
        self.sigmaH = bd.zeros((self.grid.Nx, self.thickness, self.grid.Nz, 3))
        self.sigmaH[:, :-1, :, 1] = sigma[None, :, None]


class _PMLZlow(PML):
    """ A perfectly matched layer to place where Z is low. """

    def _set_locations(self):
        self.loc = (slice(None), slice(None), slice(None, self.thickness), slice(None))
        self.locx = (slice(None), slice(None), slice(None, self.thickness), 0)
        self.locy = (slice(None), slice(None), slice(None, self.thickness), 1)
        self.locz = (slice(None), slice(None), slice(None, self.thickness), 2)

    def _set_shape(self):
        self.shape = (self.grid.Nx, self.grid.Ny, self.thickness)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(self.thickness - 0.5, -0.5, -1.0))
        self.sigmaE = bd.zeros((self.grid.Nx, self.grid.Ny, self.thickness, 3))
        self.sigmaE[:, :, :, 2] = sigma[None, None, :]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(self.thickness - 1.0, 0, -1.0))
        self.sigmaH = bd.zeros((self.grid.Nx, self.grid.Ny, self.thickness, 3))
        self.sigmaH[:, :, :-1, 2] = sigma[None, None, :]


class _PMLZhigh(PML):
    """ A perfectly matched layer to place where Z is high. """

    def _set_locations(self):
        self.loc = (slice(None), slice(None), slice(-self.thickness, None), slice(None))
        self.locx = (slice(None), slice(None), slice(-self.thickness, None), 0)
        self.locy = (slice(None), slice(None), slice(-self.thickness, None), 1)
        self.locz = (slice(None), slice(None), slice(-self.thickness, None), 2)

    def _set_shape(self):
        self.shape = (self.grid.Nx, self.grid.Ny, self.thickness)

    def _set_sigmaE(self):
        sigma = self._sigma(bd.arange(0.5, self.thickness + 0.5, 1.0))
        self.sigmaE = bd.zeros((self.grid.Nx, self.grid.Ny, self.thickness, 3))
        self.sigmaE[:, :, :, 2] = sigma[None, None, :]

    def _set_sigmaH(self):
        sigma = self._sigma(bd.arange(1.0, self.thickness, 1.0))
        self.sigmaH = bd.zeros((self.grid.Nx, self.grid.Ny, self.thickness, 3))
        self.sigmaH[:, :, :-1, 2] = sigma[None, None, :]


def DomainBorderPML(grid, border_cells=5):
    '''
    Some problem setups require a layer of PML all the way around the problem.
    This is a convenience function to add such a layer to an existing grid.
    Caution: Alters grid in-place.
    '''
    # Doesn't return anything, unlike other .boundaries functions - is that breaking the API?
    # There might be a more straightforward numpy slicing solution...
    # maybe with
    # raw = np.pad(raw, [(pcb.pml_cells, pcb.pml_cells), (pcb.pml_cells, pcb.pml_cells),
    #    (pcb.pml_cells, pcb.pml_cells)], mode='constant') and then indexing the grid by that?

    if(grid.Nx < border_cells*2 or grid.Ny < border_cells*2 or grid.Nz < border_cells*2):
        raise IndexError("PML border_cells larger than domain!")

    #overly-complicated slicing doesn't overlap,
    #haven't checked if that's important

    #top and bottom
    grid[:, : ,0:border_cells] = PML()
    grid[:, : ,-border_cells:] = PML()

    #left and right
    grid[0:border_cells, :, border_cells:-border_cells] = PML()
    grid[-border_cells:, :, border_cells:-border_cells] = PML()

    #front and back
    grid[border_cells:-border_cells, 0:border_cells, border_cells:-border_cells] = PML()
    grid[border_cells:-border_cells, -border_cells:, border_cells:-border_cells] = PML()
