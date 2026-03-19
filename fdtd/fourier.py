
# def pretty_freqs():
#     ["KHz", "MHz", "GHz", "THz"]
#     {:.2f}"\
#                 .format(fft_bin_resolution)

# In the electrical domain,

# https://inst.eecs.berkeley.edu/~ee232/sp17/discussions/Discussion%207%20-%20Photonic%20circuit%20simulation.pptx

# in the optical domain, the impedance would just be that of free space?

from math import ceil
from .backend import backend as bd
from .detectors import LineDetector, BlockDetector, CurrentDetector
from .sources import SoftArbitraryPointSource

class FrequencyRoutines:

    def __init__(self, grid, objs):
        """Initialize the FrequencyRoutines with grid and objects."""
        self.grid = grid
        self.objs = objs
        
        # Categorize objects into detectors and sources
        self.detectors = []
        self.sources = []
        for obj in objs:
            if isinstance(obj, (LineDetector, BlockDetector, CurrentDetector)):
                self.detectors.append(obj)
            elif isinstance(obj, SoftArbitraryPointSource):
                self.sources.append(obj)
        
        # Store time step from grid if available
        self.dt = getattr(grid, 'dt', None)

    def compute_padding(self, input_data, dt, freq_window_tuple=None,
        fft_num_bins_in_window=None, fft_bin_freq_resolution=None):
        """
        input_data must be a 1d array with the time history of one detector. the length of input_data
        is expected to be the same as time_steps_passed.

        Does not apply the padding to input_data,
        since multiple vectors will probably need the same padding and it
        seems to make more sense to do that in the caller.

        - fft_num_bins
        - FFT bin resolution (optional) Hz.
        """
        input_length = len(input_data)
        total_time = input_length * dt
        
        # Determine number of FFT bins
        if fft_num_bins_in_window is not None:
            num_bins = fft_num_bins_in_window
        elif fft_bin_freq_resolution is not None:
            # Calculate bins based on desired frequency resolution
            # num_bins = total_time / frequency_resolution
            num_bins = int(ceil(total_time * fft_bin_freq_resolution))
        else:
            # Default to input length
            num_bins = input_length
        
        # Calculate padding needed
        if num_bins > input_length:
            padding = num_bins - input_length
        else:
            padding = 0
            
        return padding

    def compute_frequencies(self, length_with_padding, dt,
        freq_window_tuple=None):
        """
        Outputs the
        The indexes are for the real-frequency part of the span.
        """
        # Frequency resolution
        df = 1.0 / (length_with_padding * dt)
        
        # Number of frequency points (positive frequencies only for real signal)
        num_freqs = length_with_padding // 2 + 1
        
        # Generate frequency array
        freqs = bd.arange(num_freqs) * df
        
        # Apply frequency window if specified
        if freq_window_tuple is not None:
            f_min, f_max = freq_window_tuple
            mask = (freqs >= f_min) & (freqs <= f_max)
            freqs = freqs[mask]
            
        return freqs

    def S_parameters(self, waveform, node):
        """TODO: Implement this function"""
        pass

    def export_touchstone_s2p(self):
        """TODO: Implement this function"""
        pass

    def FFT(self, freq_window_tuple=None, fft_num_bins_in_window=None,
        fft_bin_freq_resolution=None):
        """
        FIXME: If is type BlockDetector or other similar output,
        for now the fft of only one index is returned.
        """
        """TODO: Implement this function"""
        pass

    def impedance(self, freq_window_tuple=None, fft_num_bins_in_window=None,
        fft_bin_freq_resolution=None):
        """
        Takes a single "node", a current and voltage record. The form of:
        SoftArbitraryPointSource or tuple.
        """
        """TODO: Implement this function"""
        pass

    def plot_impedance(self, freq_window_tuple=None, fft_num_bins_in_window
        =None, fft_bin_freq_resolution=None):
        """
        Frequencies are in Hz.
        """
        """TODO: Implement this function"""
        pass
        # power_spectrum = -1.0*((voltage_spectrum[begin_freq:end_freq]*np.conj(current_spectrum[begin_freq:end_freq])).real)
        # power_spectrum /= np.linalg.norm(power_spectrum)
        # plt.plot(spectrum_freqs[begin_freq:end_freq],power_spectrum)
