"""Movie IO and processing classes.

Provides the Movie base class and format-specific subclasses for reading frames,
creating projection images, and applying corrections.
"""

import itertools
import warnings
from tqdm.auto import tqdm
import re
import json
from dataclasses import dataclass
from pathlib import Path
import tifffile
import numpy as np
# from matchpoint import MatchPoint
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import xarray as xr
from skimage.transform import AffineTransform

import matchpoint as mp
from toolz import isiterable

from papylio.dataset import SingleMoleculeDataset
from papylio.helper_functions import get_default_parameters
# from papylio.movie.background_correction import rollingball
from papylio.timer import Timer
from papylio.log_functions import add_configuration_to_dataarray

class Movie:
    """Base class for microscopy movie/image stack handling.

    Provides abstract interface for loading, processing, and accessing
    image data from various microscopy file formats.
    """

    unit_mapping = None #mp.MatchPoint() # None Is set first time in Movie init.
    default_microscope = None

    @classmethod
    def type_dict(cls):
        """Get dictionary mapping file extensions to Movie subclasses.

        Returns
        -------
        dict
            Dictionary with file extensions as keys and Movie subclasses as values
        """
        # It is important to import all movie files to recognize them by subclasses.
        # Perhaps we can make this more elegant in some way.
        # from papylio.movie.sifx import SifxMovie
        # from papylio.movie.pma import PmaMovie
        from papylio.movie.tif import TifMovie
        from papylio.movie.nd2 import ND2Movie
        # from papylio.movie.nsk import NskMovie
        # from papylio.movie.binary import BinaryMovie
        return {extension: subclass for subclass in cls.__subclasses__() for extension in subclass.extensions}

    @classmethod
    def supported_extensions(cls):
        extensions = set()
        for cls in Movie.default_movie_classes() + Movie.custom_movie_classes():
            for extension in cls.extensions:
                extensions.add(extension)
        return extensions

    @classmethod
    def default_movie_classes(cls, extension=None):
        # It is important to import all movie files to recognize them by subclasses.
        # Perhaps we can make this more elegant in some way.
        # from papylio.movie.sifx import SifxMovie
        # from papylio.movie.pma import PmaMovie
        from papylio.movie.tif import TifMovie
        from papylio.movie.nd2 import ND2Movie
        # from papylio.movie.nsk import NskMovie
        # from papylio.movie.binary import BinaryMovie

        default_movie_classes = cls.__subclasses__()
        if extension is None:
            return default_movie_classes
        else:
            for default_movie_class in default_movie_classes:
                if extension in default_movie_class.extensions:
                    return [default_movie_class]

    @classmethod
    def custom_movie_classes(cls, extension=None):
        # from papylio.configuration import load_user_microscope_classes
        # load_user_microscope_classes()

        default_movie_classes = cls.default_movie_classes(extension)
        custom_movie_classes = []
        for default_movie_class in default_movie_classes:
            if extension is not None and extension not in default_movie_class.extensions:
                continue
            custom_movie_classes += default_movie_class.__subclasses__()

        return custom_movie_classes

    @classmethod
    def get_subclass(cls, filepath, microscope):
        filepath = Path(filepath)
        extension = filepath.suffix.lower()

        default_movie_class = cls.default_movie_classes(extension)[0]
        custom_movie_classes = cls.custom_movie_classes(extension)

        if microscope is None or len(custom_movie_classes) == 0:
            return default_movie_class
        elif microscope != 'auto':
            for custom_movie_class in cls.custom_movie_classes():
                if custom_movie_class.microscope == microscope:
                    return custom_movie_class
            else:
                raise ValueError('Unknown microscope')
        elif len(custom_movie_classes) == 1:
            return custom_movie_classes[0]
        else:
            if cls.default_microscope is None:
                custom_movie_classes = [custom_movie_class for custom_movie_class in custom_movie_classes]# if getattr(custom_movie_class(filepath), 'correct_microscope', lambda: False)()]
                number_of_correct_microscopes = len(custom_movie_classes)
                if number_of_correct_microscopes == 1:
                    custom_movie_class = custom_movie_classes[0]
                    cls.default_microscope = custom_movie_class.microscope
                elif number_of_correct_microscopes > 1:
                    raise ValueError('Multiple microscopes found for this filetype, please specify a microscope when initializing or improve the `correct_microscope` method in custom movie classes.')
                else:
                    raise ValueError('No correct microscope found for this filetype, please specify a microscope when initializing or improve the `correct_microscope` method in custom movie classes.')


            for custom_movie_class in custom_movie_classes:
                if custom_movie_class.microscope == cls.default_microscope:
                    return custom_movie_class
            else:
                raise ValueError('Default microscope not found in custom movie classes')
                # Or: return default_movie_class, but not sure what is better.

    # illuminations = ['green', 'red']
    # default_illumination = 0

    # @property
    # def njit(self):
    #     from numba import njit
    #     return njit

    def __new__(cls, filepath, microscope=None, dataset=None):
        if cls is Movie:
            subclass = cls.get_subclass(filepath, microscope)
            return object.__new__(subclass)
        else:
            return object.__new__(cls)

    def __getnewargs__(self):
        return (self.filepath, self.rotation)

    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop('file', None)
        return d

    def __setstate__(self, dict):
        self.__dict__.update(dict)

    def __init__(self, filepath, microscope=None, dataset=None):  # , **kwargs):
        """Initialize Movie object.

        Parameters
        ----------
        filepath : str or Path
            Path to the movie file
        rotation : int, optional
            Number of 90-degree rotations to apply to images (default: 0)
        """
        # if self.__class__.unit_mapping is None:
        #     self.unit_mapping = mp.MatchPoint()

        self.filepath = Path(filepath)
        self.directory = self.filepath.parent
        self.name = self.filepath.name

        if dataset is None:
            dataset = SingleMoleculeDataset(filepath.with_suffix('.nc'))
        self.dataset = dataset

        self._with_counter = 0
        self.fov_index = None
        # self.filepaths = [Path(filepath) for filepath in filepaths] # For implementing multiple files, e.g. two channels over two files
        self.is_mapping_movie = False

        # self.correct_images = False

        self.chunk_size = 100
        self.use_dask = False

        if not self.filepath.suffix == '.sifx':
            self.writepath = self.filepath.parent
            self.name = self.filepath.with_suffix('').name

        self._common_corrections = xr.Dataset()
        self._channel_mapping = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for base in cls.__mro__[1:]:
            for name, attr in vars(base).items():
                if isinstance(attr, property) and name in cls.__dict__:
                    raw_value = cls.__dict__[name]
                    if not isinstance(raw_value, property):
                        delattr(cls, name)
                        attr.fset(cls, raw_value)

    def __enter__(self):
        """Context manager entry point. Opens file for reading."""
        if self._with_counter == 0:
            self.open()
        self._with_counter += 1

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point. Closes file when exiting context."""
        self._with_counter -= 1
        if self._with_counter == 0:
            self.close()

    def __repr__(self):
        """Return string representation of Movie object."""
        return (f'{self.__class__.__name__}({str(self.filepath)})')

    def __getattr__(self, name):
        if not self.dataset.exists or not 'contains_metadata' in self.dataset.attributes:
            self.read_metadata()

        try:
            return getattr(self.dataset, name)
        except AttributeError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}",
                name=name, obj=self,
            )

    ### GENERAL ###

    @property
    def configuration(self):
        configuration = {name: getattr(self, name) for name in ['rotation', 'channels', 'channel_arrangement', 'illuminations', 'illumination_arrangement']}
        for name, correction in self.corrections.data_vars.items():
            if 'configuration' in correction.attrs:
                configuration[name] = correction.attrs['configuration']
            else:
                configuration[name] = None
        return configuration

    ### METADATA ###

    def read_metadata(self):
        """Read and parse file header.

        Calls the subclass-specific _read_metadata() method.
        """
        with self:
            self._read_metadata()
            self.dataset.set_attribute(contains_metadata=1)

    ### PIXELS ###

    @property
    def pixel_size(self):
        return self.dataset.pixel_size

    @pixel_size.setter
    def pixel_size(self, value):
        self.dataset.set_attribute(pixel_size=value)

    @property
    def data_type(self):
        return np.dtype(self.dataset.datatype)

    @data_type.setter
    def data_type(self, value):
        self.dataset.set_attribute(data_type=str(value))
        self.intensity_range = (np.iinfo(value).min, np.iinfo(value).max) #TODO: Check whether this is used

    @property
    def bitdepth(self):
        """int : Bit depth of the image data (e.g., 8, 16, 32)"""
        return self.data_type.itemsize * 8  # 8 bits in a byte

    ### MOVIE PROPERTIES ###

    @property
    def rotation(self):
        if 'rotation' not in self.dataset:
            raise RuntimeError("rotation not set")
        return self.dataset.rotation

    @rotation.setter
    def rotation(self, value):
        self.dataset.set_attribute(rotation=value)

    @property
    def movie_size(self):
        return self.dataset.movie_size

    @movie_size.setter
    def movie_size(self, value):
        self.dataset.set_attribute(movie_size=value)

    @property
    def width(self):
        if self.rotation % 2 == 0:
            return self.movie_size[0]
        else:
            return self.movie_size[1]

    @property
    def height(self):
        if self.rotation % 2 == 0:
            return self.movie_size[1]
        else:
            return self.movie_size[0]

    @property
    def width_metric(self):
        return self.width * self.pixel_size[0]

    @property
    def height_metric(self):
        return self.height * self.pixel_size[1]

    @property
    def boundaries(self):
        horizontal_boundaries = np.array([0, self.width])
        vertical_boundaries = np.array([0, self.height])
        return np.vstack([horizontal_boundaries, vertical_boundaries]).T

    @property
    def boundaries_metric(self):
        # Formatted as two coordinates, with the lowest and highest x and y values respectively
        horizontal_boundaries = np.array([0, self.width_metric])
        vertical_boundaries = np.array([0, self.height_metric])
        return np.vstack([horizontal_boundaries, vertical_boundaries]).T

    @property
    def pixels_per_frame(self):
        """int : Total number of pixels in one frame (width × height)"""
        return self.width * self.height

    @property
    def bytes_per_frame(self):
        """int : Number of bytes per frame"""
        return self.data_type.itemsize * self.pixels_per_frame

    @property
    def stage_coordinates(self):
        return self.dataset.stage_coordinates

    @stage_coordinates.setter
    def stage_coordinates(self, value):
        self.dataset.set_attribute(stage_coordinates=value)

    @property
    def pixel_to_stage_coordinates_transformation(self):
        #TODO: Check whether the flipping implementation is correct for different microscopes, i.e. whether the stage coordinates are flipped with respect to the pixel coordinates and whether this is correctly implemented by flipping the stage coordinates in the translation part of the transformation.
        pixels_to_um = AffineTransform(scale=self.pixel_size)
        pixels_um_to_stage_coordinates_um = AffineTransform(translation=np.flip(self.stage_coordinates))
        pixels_to_stage_coordinates_um = pixels_to_um + pixels_um_to_stage_coordinates_um
        return pixels_to_stage_coordinates_um

    @property
    def boundaries_stage(self):
        return self.pixel_to_stage_coordinates_transformation(self.channels[0].boundaries)

    @property
    def psf_size(self):
        return self.dataset.psf_size

    @psf_size.setter
    def psf_size(self, value):
        self.dataset.set_attribute(psf_size=value)

    ### FRAMES & TIME ###

    @property
    def number_of_frames(self):
        # TODO: Check whether this is useful or whether it can be derived from the frame dimension in the dataset.
        return self.dataset.number_of_frames

    @number_of_frames.setter
    def number_of_frames(self, value):
        self.dataset.set_attribute(number_of_frames=value)

    @property
    def frame_indices(self):
        if 'frame' not in self.dataset:
            frame_indices = xr.DataArray(np.arange(self.number_of_frames), dims='frame')
            self.dataset.set_coordinate(frame=frame_indices)
        return self.dataset.frame.values

    def frame_indices_with_illumination(self, frame_indices=None, illuminations=None):
        if frame_indices is None:
            frame_indices = self.frame_indices
        if illuminations is None:
            illuminations = self.illuminations

        illumination_indices = self.get_illumination_indices_from_names(illuminations)
        frame_indices = frame_indices[np.isin(self.illumination_index_per_frame.values[frame_indices], illumination_indices)]
        if len(frame_indices) == 0:
            raise ValueError(f'No frames found for illuminations {illuminations}')
        return frame_indices

    @property
    def time(self):
        """xr.DataArray : Time coordinate for each frame"""
        return self.dataset.time

    @time.setter
    def time(self, value):
        """Set time coordinate for frames."""
        self.dataset.set_coordinate(time=value)

    ### CHANNELS ###

    @property
    def channels(self):
        if 'channel' not in self.dataset:
            raise RuntimeError("channels not set")
        return self.dataset.channel.values.tolist()

    @channels.setter
    def channels(self, value):
        if 'channel' in self.dataset and len(value) != len(self.dataset.channel):
            raise ValueError("Number of channels must match existing channels")
        self.dataset.set_coordinate(channel=value)

    @property
    def channel_arrangement(self):
        if 'channel_arrangement' not in self.dataset:
            raise RuntimeError("channel_arrangement not set")
        return self.dataset.channel_arrangement.tolist()

    @channel_arrangement.setter
    def channel_arrangement(self, value):
        # [[[0,1]]] # First level: frames, second level: y within frame, third level: x within frame
        self.dataset.set_attribute(channel_arrangement=value)

    @property
    def channel_indices(self):
        return xr.DataArray(np.array(self.channel_arrangement).flatten(), dims='channel')

    @property
    def channel_rows(self):
        """int : Number of channel rows in channel arrangement"""
        return len(self.channel_arrangement[0])

    @property
    def channel_columns(self):
        """int : Number of channel columns in channel arrangement"""
        return len(self.channel_arrangement[0][0])

    @property
    def number_of_channels(self):
        """ int : number of channels in the movie

        Setting the number of channels will divide the image horizontally in equally spaced channels.
        """
        return len(self.channels)

    @property
    def number_of_channels_per_frame(self):
        return np.product(self.channel_arrangement.shape[1:])

    @property
    def channel_width(self):
        """int : Width of this channel in pixels (read-only)"""
        return self.width // len(self.channel_arrangement[0][0])

    @property
    def channel_height(self):
        """int : Height of this channel in pixels (read-only)"""
        return self.height // len(self.channel_arrangement[0])

    @property
    def channel_boundaries(self):
        horizontal_boundaries = np.array([0, self.channel_width])
        vertical_boundaries = np.array([0, self.channel_height])
        return np.vstack([horizontal_boundaries, vertical_boundaries]).T

    def get_channel_indices_from_names(self, channel_names):
        if channel_names in [None, 'all']:
            channel_indices = np.arange(len(self.channels))
            return channel_indices

        if not (isinstance(channel_names, list) or isinstance(channel_names, tuple)):
            channel_names = [channel_names]
        channel_indices = []
        for channel_name in channel_names:
            if isinstance(channel_name, int):
                if channel_name < 0 or channel_name >= len(self.channels):
                    raise ValueError(f'Channel index "{channel_name}" out of range')
                channel_index = channel_name
            else:
                if channel_name not in self.channels:
                    raise ValueError(f'Unknown channel name "{channel_name}"')
                channel_index = self.channels.index(channel_name)
            channel_indices.append(channel_index)
        return channel_indices

    ## Mapping ##

    @property
    def channel_mapping(self):
        if self._channel_mapping is None:
            if self.unit_mapping is None:
                self.unit_mapping = mp.MatchPoint()
            self._channel_mapping = [self.unit_mapping, ] * (self.number_of_channels - 1)
        return self._channel_mapping

    @channel_mapping.setter
    def channel_mapping(self, value):
        self._channel_mapping = value

    ### ILLUMINATIONS ###

    @property
    def illuminations(self):
        if 'illumination' not in self.dataset:
            raise RuntimeError("illuminations not set")
        return self.dataset.illumination.values.tolist()

    @illuminations.setter
    def illuminations(self, value):
        if 'illumination' in self.dataset and len(value) != len(self.dataset.illumination):
            raise ValueError("Number of illuminations must match existing illuminations")
        self.dataset.set_coordinate(illumination=value)

    @property
    def illumination_arrangement(self):
        if 'illumination_arrangement' not in self.dataset:
            raise RuntimeError("illumination_arrangement not set")
        return self.dataset.illumination_arrangement

    @illumination_arrangement.setter
    def illumination_arrangement(self, value):
        self.dataset.set_attribute(illumination_arrangement=value)

    @property
    def illumination_indices(self):
        return xr.DataArray(list(range(len(self.illuminations))), dims='illumination')

    @property
    def number_of_illuminations(self):
        """int : Number of illumination channels in the movie"""
        return len(self.illuminations)

    @property
    def number_of_illuminations_in_movie(self):
        """ int : number of channels in the movie

        Setting the number of channels will divide the image horizontally in equally spaced channels.
        """
        return len(self.illumination_indices_in_movie)

    @property
    def illumination_index_per_frame(self):
        if 'illumination_index_per_frame' not in self.dataset:
            if 'illumination_arrangement' in self.dataset:
                illumination_index_per_frame = xr.DataArray(
                    np.resize(self.illumination_arrangement, self.number_of_frames),
                    dims='frame', coords={'frame': self.frame_indices})
                self.dataset.set_coordinate(illumination_index_per_frame=illumination_index_per_frame)
            else:
                raise RuntimeError("illumination_arrangement or illumination_index_per_frame not set")
        return self.dataset.illumination_index_per_frame

    @illumination_index_per_frame.setter
    def illumination_index_per_frame(self, value):
        self.dataset.set_coordinate(illumination_index_per_frame=value)
        self.illumination_arrangement = value

    @property
    def illumination_indices_in_movie(self):
        return np.unique(self.illumination_index_per_frame)

    def get_illumination_indices_from_names(self, illuminations):
        """Get list of illumination indices by illumination names.

        Parameters
        ----------
        illumination_names : str, list, or None
            Illumination name(s)

        Returns
        -------
        list
            List of illumination indices
        """
        # illuminations = cls.get_illuminations_from_names(illumination_names)
        if illuminations in [None, 'all']:
            illuminations = self.illuminations

        if not isinstance(illuminations, list):
            illuminations = [illuminations]

        illumination_indices = []
        for illumination in illuminations:
            if illumination in self.illuminations:
                illumination_indices.append(self.illuminations.index(illumination))
            elif isinstance(illumination, int):
                illumination_indices.append(illumination)
            else:
                None

        return illumination_indices

    ### FRAME PROCESSING ###

    def read_frame(self, frame_index, **kwargs):
        """Read a single frame from the movie.

        Parameters
        ----------
        frame_index : int
            Index of frame to read
        **kwargs
            Additional keyword arguments passed to read_frames()

        Returns
        -------
        np.ndarray or xr.DataArray
            Single frame image data
        """
        return self.read_frames([frame_index], **kwargs).squeeze(axis=0)

    def read_frames(self, frame_indices=None, apply_corrections=True, xarray=True, flatten_channels=False):
        """Read multiple frames from the movie.

        Parameters
        ----------
        frame_indices : list or np.ndarray, optional
            Indices of frames to read. If None, reads all frames (default: None)
        apply_corrections : bool, optional
            If True, apply flatfield/darkfield corrections (default: True)
        xarray : bool, optional
            If True, return xarray DataArray; else return numpy array (default: True)
        flatten_channels : bool, optional
            If True, combine channels back into spatial dimensions (default: False)

        Returns
        -------
        np.ndarray or xr.DataArray
            Array of image frames with shape (frame, channel, y, x)
        """
        if frame_indices is None:
            frame_indices = self.frame_indices

        frames = self._read_frames(frame_indices)
        frames = np.rot90(frames, self.rotation, axes=(1, 2))

        if len(self.channel_arrangement) > 1:
            raise NotImplementedError('Channel arrangement where frames indicated different channels not implemented')
            # Perhaps remove the outermost layer from channel_configuration
            # Or add this to separate and flatten channels

        frames = self.separate_channels(frames, self.channel_arrangement)

        if apply_corrections:  # and self.correct_images
            frames = self.apply_corrections(frames, frame_indices)

        if xarray:
            frames = self.frames_to_xarray_dataarray(frames, frame_indices)

        if flatten_channels:
            frames = self.flatten_channels(frames, self.channel_arrangement)

        return frames

    @staticmethod
    def separate_channels(frames, channel_arrangement):
        """Separate channels from spatial dimensions.

        Splits frames from single image dimension into separate channel dimension
        based on channel_arrangement pattern.

        Parameters
        ----------
        frames : np.ndarray or xr.DataArray
            Input frames with channels arranged spatially
        channel_rows : int
            Number of channel rows in channel arrangement
        channel_columns : int
            Number of channel columns in channel arrangement

        Returns
        -------
        np.ndarray or xr.DataArray
            Frames with channel as separate dimension
        """

        channel_arrangement = np.array(channel_arrangement)
        channel_frames, channel_rows, channel_columns = channel_arrangement.shape

        frames = xr.apply_ufunc(
            expand_axes, frames, input_core_dims=[['y', 'x']], output_core_dims=[['channel', 'y', 'x']],
            exclude_dims=set(['y', 'x']),
            kwargs={"expand_into": (channel_rows, channel_columns), "from_axes": (-2, -1),
                    "to_axes": (frames.ndim,) * 2, "new_axes_positions": [-3]}
        )

        order = channel_arrangement.flatten()
        inverse_order = np.argsort(order)
        frames = frames[..., inverse_order, :, :]

        return frames

    @staticmethod
    def flatten_channels(frames, channel_arrangement):
        """Combine channel dimension back into spatial dimensions.

        Parameters
        ----------
        frames : np.ndarray or xr.DataArray
            Frames with channel as separate dimension
        channel_rows : int
            Number of channel rows in channel arrangement
        channel_columns : int
            Number of channel columns in channel arrangement

        Returns
        -------
        np.ndarray or xr.DataArray
            Frames with channels arranged spatially
        """
        channel_arrangement = np.array(channel_arrangement)
        channel_frames, channel_rows, channel_columns = channel_arrangement.shape

        order = channel_arrangement.flatten()
        frames = frames[..., order, :, :]

        return xr.apply_ufunc(
            expand_axes, frames, input_core_dims=[['channel', 'y', 'x']], output_core_dims=[['y', 'x']],
            exclude_dims=set(['x', 'y']),
            kwargs={"expand_into": (channel_rows, channel_columns), "from_axes": (-2, -1),
                    "to_axes": (-3, -3),
                    "inverse": True, "squeeze": True}
        )

    def frames_to_xarray_dataarray(self, frames, frame_indices):
        """Convert frame array to xarray DataArray with coordinates.

        Parameters
        ----------
        frames : np.ndarray
            Frame array to convert
        frame_indices : array-like
            Frame indices for coordinates

        Returns
        -------
        xr.DataArray
            DataArray with frame, channel, y, x dimensions and coordinates
        """
        frames = xr.DataArray(frames,
                              dims=('frame', 'channel', 'y', 'x'),
                              coords={'frame': frame_indices,
                                      'illumination': self.illumination_index_per_frame[frame_indices],
                                      'channel': self.channels})

        if self.time is not None:
            frames = frames.assign_coords(time=self.time[frames.frame])

        return frames

    def show(self):
        from papylio.gui.image_widget import ImageWidgetSingle
        ImageWidgetSingle(image=self)

    ### IMAGES ###

    ## Configuration ##

    @property
    def images_directory(self):
        return self.directory / (self.name + '_images')

    @classmethod
    def image_configuration_from_filename(cls, filename):
        """Extract image metadata from filename using regex patterns.

        Parses standardized filename format to extract FOV index, projection type,
        frame range, illumination index, and correction flags.

        Parameters
        ----------
        filename : str
            Image filename to parse

        Returns
        -------
        dict
            Dictionary containing extracted image metadata

        Notes
        -----
        Filename format patterns recognized:
        - _fov{N}: Field of view index
        - _ave/_max: Projection type
        - _f{start}-{end}-{interval}: Frame range
        - _i{N}: Illumination index
        - _raw: Indicates raw (uncorrected) image
        """
        image_info = {}

        fov_index_result = re.search(r'(?<=_fov)\d*(?=[_.])', filename)
        if fov_index_result is not None:
            image_info['fov_index'] = int(fov_index_result.group())

        if '_ave' in filename:
            image_info['projection'] = 'average'
        elif '_max' in filename:
            image_info['projection'] = 'maximum'

        frame_start = re.search(r'(?<=_f)\d*(?=[-])', filename)
        if frame_start is not None:
            frame_end = re.search(rf'(?<=_f{frame_start.group()}-)\d*(?=[-_.])', filename)
            frame_interval = re.search(rf'(?<=_f{frame_start.group()}-{frame_end.group()}-)\d*(?=[_.])', filename)
            if frame_end is not None:
                frame_range = (int(frame_start.group()), int(frame_end.group()))
            else:
                raise ValueError('Invalid filename')
            if frame_interval is not None:
                frame_range += (int(frame_interval.group()),)
            image_info['frame_range'] = frame_range

        illumination_result = re.search(r'(?<=_i)\d*(?=[_.])', filename)
        if illumination_result is None:
            image_info['illumination_index'] = None  # list(self.illumination_indices.values)
        else:
            image_info['illumination_index'] = int(illumination_result.group())

        # channel_result = re.search('(?<=_c)\d*(?=[_.])', filename)
        # if channel_result is None:
        #     image_info['channel_indices'] = list(self.channel_indices.values)
        # else:
        #     image_info['channel_indices'] = int(channel_result.group())

        # fov_index = re.search('(?<=_fov)\d*(?=[_.])', filename)
        # if fov_index is not None:
        #     fov_index = int(fov_index)
        #     image_info['fov_index'] = fov_index

        illumination_result = re.search('_raw', filename)
        if illumination_result is None:
            image_info['apply_corrections'] = True
        else:
            image_info['apply_corrections'] = False

        overlay_result = re.search('_overlay', filename)
        if overlay_result is None:
            image_info['overlay_channels'] = False
        else:
            image_info['overlay_channels'] = True

        return image_info

    def image_configuration_to_filename(self, filename, fov_index=None, **image_configuration):
        """Construct standardized filename from base name and image metadata.

        Parameters
        ----------
        filename : str
            Base filename
        fov_index : int, optional
            Field of view index (default: None)
        projection_image_configuration : keyword arguments

        Returns
        -------
        str
            Formatted filename with metadata embedded
        """
        image_configuration_default = get_default_parameters(self.make_image)

        unknown = image_configuration.keys() - image_configuration_default.keys()
        if unknown:
            raise TypeError(
                f"{self.make_image.__qualname__}() got unexpected image configuration "
                f"argument(s): {', '.join(sorted(map(repr, unknown)))}. "
                f"Valid arguments are: {', '.join(sorted(image_configuration_default))}."
            )

        image_configuration = image_configuration_default | image_configuration

        # if 'fov_info' in self.__dict__.keys() and self.fov_info: # Or hasattr(self, 'fov_info')
        if fov_index is not None:
            # filename += f'_fov{self.fov_info["fov_chosen"]:03d}'
            filename += f'_fov{fov_index:03d}'

        projection = image_configuration.get('projection', None)
        if projection is not None:
            filename += '_' + projection[:3]

        frames = image_configuration.get('frames', None)
        if isinstance(frames, slice) or isinstance(frames, range):
            start = "0" if frames.start is None else frames.start
            stop = "end" if frames.stop is None else frames.stop
            step = '' if frames.step in (None, 1) else f'-{frames.step}'
            filename += f'_f{start}-{stop}{step}'
        else:
            filename += f'_f-custom'

        channels = image_configuration.get('channels', None)
        if channels is not None:  # and self.number_of_illuminations_in_movie > 1:
            channel_indices = self.get_channel_indices_from_names(channels)
            channels = [self.channels[i] for i in channel_indices]
            filename += f"_c-{''.join(str(channel) + '+' for channel in channels)}"[:-1]

        illuminations = image_configuration.get('illuminations', None)
        if illuminations is not None:  # and self.number_of_illuminations_in_movie > 1:
            illumination_indices = self.get_illumination_indices_from_names(illuminations)
            illuminations = [self.illuminations[i] for i in illumination_indices]
            filename += f"_i-{''.join(str(illumination) + '+' for illumination in illuminations)}"[:-1]

        apply_corrections = image_configuration.get('apply_corrections', True)
        if not apply_corrections:
            filename += '_raw'

        overlay_channels = image_configuration.get('overlay_channels', False)
        if overlay_channels:
            filename += '_overlay'

        return filename

    def saveas_tif(self):
        tif_filepath = self.writepath.joinpath(self.name + '.tif')
        tif_filepath.unlink(missing_ok=True)

        for i in range(self.number_of_frames):
            frame = self.read_frames([i], apply_corrections=False, xarray=False)
            tifffile.imwrite(tif_filepath, frame, append=True)

    def project_frames(self, frame_indices, projection='average', **read_frames_kwargs):
        image = self.separate_channels(np.zeros((self.height, self.width)).astype('float64'), self.channel_arrangement)
        frame_indices_subsets = np.array_split(frame_indices, len(frame_indices) // self.chunk_size + 1)

        import sys

        if projection == 'average':
            number_of_frames = len(frame_indices)
            with self:
                for frame_indices_subset in tqdm(frame_indices_subsets, desc='Projection image', file=sys.stdout, leave=None):
                    frames = self.read_frames(frame_indices_subset, **read_frames_kwargs)
                    image = image + frames.sum(axis=0)
                # TODO: Check whether this is a good way to average, i.e. do the values not get too big.
            image = (image / number_of_frames)
        elif projection == 'maximum':
            with self:
                for frame_indices_subset in tqdm(frame_indices_subsets, desc='Projection image', file=sys.stdout, leave=None):
                    frames = self.read_frames(frame_indices_subset, **read_frames_kwargs)
                    image = np.maximum(image, frames.max(axis=0))
        return image.astype('float32')

    def overlay_channels(self, image):
        """Overlay channels on top of image."""

        #TODO: Make this work for any number of channels

        if image.ndim == 3:
            image = image[None, ...]

        channels = image.channel
        for i in range(image.shape[0]):
            for j in range(1, image.shape[1]):
                channel_index = self.get_channel_indices_from_names(channels[j])[0]
                channel_mapping = self.channel_mapping[channel_index - 1]
                image[i, j, :, :] = channel_mapping.transform_image(image[i, j, :, :].values, inverse=True)
        image = image.sum(axis=1, keepdims=True)
        image['channel'] = ['overlay']
        main_channel_index = self.get_channel_indices_from_names(channels[0])[0]
        image.attrs['channel_arrangement'] = [[[main_channel_index]]]
        return image

    def make_image(self, frames=0, channels=None, illuminations=None,
                  projection=None, apply_corrections=True, overlay_channels=False,# flatten_channels=False,
                  xarray=False):
        """ Construct a projection image
        Determine a projection image for a number_of_frames starting at start_frame.
        i.e. [start_frame, start_frame + number_of_frames)

        Parameters
        ----------
        projection : str
            'average' for average image
            'maximum' for maximum projection image
        start_frame : int
            Frame to start with
        number_of_frames : int
            Number of frames to average over
        write : bool
            If true, a tif file will be saved in writepath

        Returns
        -------
        np.ndarray
            2d image array with the projected image
        """
        if frames is None:
            frame_indices = self.frame_indices
        elif isinstance(frames, slice):
            frame_indices = self.frame_indices[frames]
            # frames = str(frames).replace('slice(','').replace(',',':').replace(')','').replace(' ','')
        elif isinstance(frames, range):
            frame_indices = list(frames)
            # frames = str(frames).replace('range(','').replace(',',':').replace(')','').replace(' ','')
        elif isinstance(frames, str) and ':' in frames:
            frame_indices = list(range(*[int(n) if not n == 'None' else None for n in frames.split(':')]))
        elif isinstance(frames, int):
            frame_indices = [frames]
        else:
            frame_indices = frames

        frame_indices = np.array(frame_indices)

        if np.max(frame_indices) > self.number_of_frames-1:
            raise ValueError(f'Incorrect frame indices, choose frames between 0 and {self.number_of_frames - 1}')

        # Select frame_indices with illumination
        frame_indices = self.frame_indices_with_illumination(frame_indices, illuminations)

        if projection is None:
            image = self.read_frames(frame_indices, apply_corrections=apply_corrections, xarray=True, flatten_channels=False)
        else:
            image = self.project_frames(frame_indices, projection=projection, apply_corrections=apply_corrections,
                                         xarray=False, flatten_channels=False)
            image = self.frames_to_xarray_dataarray(image[None,:,:,:], [0])
            image = image.drop_vars(['frame', 'illumination', 'time'])
        image.attrs['channel_arrangement'] = self.channel_arrangement

        if channels is not None:
            channel_indices = self.get_channel_indices_from_names(channels)
            image = image[...,channel_indices,:,:]
            image.attrs['channel_arrangement'] = [[list(range(len(channel_indices)))]]

        if overlay_channels:
            image = self.overlay_channels(image)

        # if flatten_channels:
        #     image = self.flatten_channels(image, self.channel_arrangement)

        image.attrs['movie_configuration'] = json.dumps(self.configuration)
        image = add_configuration_to_dataarray(image, Movie.make_image, locals(), units='a.u.')
        image.attrs["image_configuration"] = image.attrs.pop("configuration")

        return image

    # def make_projection_images(self, projection='average', frame_range=(0, 20)):
    #     # Perhaps put this in make_projection_image as a special type of cmap
    #     for illumination_index in range(self.number_of_illuminations_in_movie):
    #         image = self.make_projection_image(projection, frame_range=(0,20), illumination=illumination_index,
    #                                            flatten_channels=False)
    #         channel_images = []
    #         for channel_index in range(self.number_of_channels):
    #             channel_image = image[channel_index]
    #             channel_image = (channel_image - self.intensity_range[0]) / (self.intensity_range[1] - self.intensity_range[0]) # TODO: make separate intensity range for each channel
    #             # channel_images.append(self.channels[channel_index].colour_map(channel_image, bytes=True))
    #             channel_images.append(channel_image)
    #
    #         images_combined = np.hstack(channel_images)
    #         filename = Movie.image_info_to_filename(self.name, fov_index=self.fov_index, projection=projection,
    #                                                 frame_range=frame_range, illumination=illumination_index)
    #         filepath = self.writepath.joinpath(filename)
    #         plt.imsave(filepath.with_suffix('.png'), images_combined)

    def normalize_image_configuration(self, image_configuration):
        if 'channels' in image_configuration:
            channel_indices = self.get_channel_indices_from_names(image_configuration['channels'])
            image_configuration['channels'] = [self.channels[i] for i in channel_indices]
        else:
            image_configuration['channels'] = self.channels

        if 'illuminations' in image_configuration:
            illumination_indices = self.get_illumination_indices_from_names(image_configuration['illuminations'])
            illumination_indices = np.intersect1d(illumination_indices, self.illumination_indices_in_movie)
        else:
            illumination_indices = self.illumination_indices_in_movie
        image_configuration['illuminations'] = [self.illuminations[i] for i in illumination_indices]

        return image_configuration

    def get_image(self, load=True, only_save_projections=True, **image_configuration):
        """
        Get or generate a projection image.

        Parameters:
            load (bool, optional): Whether to try loading an existing image from disk. Default is True.
            **kwargs: Additional configuration parameters for image projection.

        Returns:
            numpy.ndarray: The projection image.
        """
        # TODO: Add option to flatten channels?
        # TODO: Check handling of frame_range = (0, None)

        if not self.images_directory.exists():
            self.images_directory.mkdir(exist_ok=True)

        image_configuration = self.normalize_image_configuration(image_configuration)

        if load:
            image = self.load_image(self.images_directory / self.name, **image_configuration)
        else:
            image = None

        if image is None:
            image = self.save_image(**image_configuration, directory=self.images_directory,
                                          only_save_projections=only_save_projections)

        return image

    def load_image(self, filepath, **image_configuration):
        image_filename = self.image_configuration_to_filename(filepath.name, **image_configuration)
        image_filepath = filepath.with_name(image_filename).with_suffix('.tif')

        if image_filepath.is_file():
            with tifffile.TiffFile(image_filepath) as tif:
                image = tif.asarray()
                metadata = tif.imagej_metadata
            channels = np.atleast_1d(metadata['Labels'])
            channel_arrangement = np.array(json.loads(metadata['channel_arrangement']))
            image = Movie.separate_channels(image, channel_arrangement)
            if image.ndim == 3:
                image = image[None, ...]
            image_configuration_metadata = metadata['image_configuration']
            from papylio.log_functions import function_arguments_to_json
            image_configuration_json = function_arguments_to_json(Movie.make_image, image_configuration)
            if image_configuration_metadata != image_configuration_json:
                warnings.warn(f'Image configuration in metadata does not match requested configuration. '
                              f'Metadata: {image_configuration_metadata}, Requested: {image_configuration_json}')
                return None
            image = xr.DataArray(image, dims=('frame', 'channel', 'y', 'x'), coords={'channel': ('channel', channels)})

            image.attrs['papylio_version'] = metadata['papylio_version']
            image.attrs['datetime'] = metadata['datetime']
            image.attrs['movie_configuration'] = metadata['movie_configuration']
            image.attrs['image_configuration'] = metadata['image_configuration']

            return image

        else:
            return None
            # raise FileNotFoundError(f'Projection image not found at {image_filepath}')

    def save_image(self, intensity_range=None, color_map='gray', directory=None, filename=None, filetype='tif',
                   only_save_projections=False, **image_configuration):
        image = self.make_image(**image_configuration)

        if directory is None:
            directory = self.writepath

        if filename is None:
            filename = self.image_configuration_to_filename(self.name, **image_configuration)

        filepath = directory / filename

        if only_save_projections and image_configuration.get('projection', None) is None:
            filetype = None
        channel_arrangement = image.attrs['channel_arrangement']
        save_image = self.flatten_channels(image, channel_arrangement)
        if filetype in ['tif', 'tiff']:
            if hasattr(self, 'pixel_size'):
                resolution = 1 / np.array(self.pixel_size)
            else:
                resolution = None
            tifffile.imwrite(filepath.with_suffix('.tif'), save_image,
                             resolution=resolution,
                             # resolutionunit='MICROMETER',
                             software='Papylio',
                             imagej=True,
                             metadata={'axes': 'TYX',
                                       'unit': 'um',
                                       'channel_arrangement': str(channel_arrangement),
                                       'Labels': image.channel.values.tolist(),
                                       'papylio_version' : image.attrs['version'],
                                       'datetime': image.attrs['datetime'],
                                       'movie_configuration': image.attrs['movie_configuration'],
                                       'image_configuration': image.attrs['image_configuration']}
                             )
            # tifffile.imwrite(filepath.with_suffix('.tif'), image,
            #                  resolution=resolution,
            #                  imagej=True,
            #                  metadata={'unit': 'um',
            #                            'axes': 'CYX',
            #                            'labels': channel_names}
            #                  )
        elif filetype in ['png']:
            filepath = filepath.with_name(filepath.name + f'_v{intensity_range[0]}-{intensity_range[1]}')
            if intensity_range is None:
                intensity_range = self.intensity_range
            plt.imsave(filepath.with_suffix('.png'), save_image, vmin=intensity_range[0], vmax=intensity_range[1],
                       cmap=color_map)

        return image

    def clear_images(self):
        """Clear all saved projection images for this movie."""
        for file in self.images_directory.glob(f'{self.name}_*.tif'):
            file.unlink()
        if self.images_directory.exists() and not any(self.images_directory.iterdir()):
            self.images_directory.rmdir()

    def show_image(self, figure=None, axes=None, unit='pixel', imshow_configuration=None, interactive=False,
                   **image_configuration):
        #TODO: Finish docstring
        """
        Show a projection image of the movie.

        Returns:
            tuple: (figure, axes)
        """
        # Split configuration based on inspect??
        # load_image = load_image, only_save_projections = only_save_projections,
        image = self.get_image(**image_configuration)

        if imshow_configuration is None:
            imshow_configuration = {}

        if unit == 'pixel':
            unit_string = ' (pixels)'
        elif unit == 'metric':
            imshow_configuration['extent'] = self.boundaries_metric.T.flatten()[[0,1,3,2]]
            unit_string = f' ({self.pixel_size_unit})'
        else:
            raise ValueError('Wrong unit value')

        if interactive:
            from papylio.gui.image_widget import ImageWidgetSingle
            image_widget = ImageWidgetSingle(image)
            return
        else:
            figure, axes = show_single_image(image[0], figure=figure, axes=axes, imshow_configuration=imshow_configuration)
            image_configuration.pop('load', None)
            title = self.image_configuration_to_filename(self.name, **image_configuration)
            figure.suptitle(title)
            return figure, axes

    ### CORRECTIONS ###

    @property
    def corrections_filepath(self):
        if hasattr(self, 'fov_index') and self.fov_index is not None:
            corrections_filepath = self.filepath.with_name(self.name + f'_fov{self.fov_index:03d}' + '.nc')
        else:
            corrections_filepath = self.filepath.with_name(self.name + '.nc')
        return corrections_filepath

    @property
    def corrections(self):
        # if self.corrections_filepath.exists():
        #     with xr.open_dataset(self.corrections_filepath, engine='h5netcdf') as dataset:
        #         corrections = xr.Dataset({value.name: value for key, value in dataset.data_vars.items()
        #                            if 'correction' in key}).load()
        # else:
        #     corrections = xr.Dataset()
        corrections = self.dataset.get_variables(search='correction').to_dataset()
        corrections = corrections.merge(self._common_corrections, compat='override')
        return corrections
    # Do we really need this?
    def determine_general_background_correction(self, method='median', frame_range=(0, 20), use_existing=False):
        from papylio.movie.background_correction import determine_single_value_background_correction
        #Todo: pass method kwargs
        if use_existing and 'general_background_correction' in self.corrections:
            return
        # self.temporal_background_correction = self.spatial_background_correction = None
        # self.save_corrections(general_background_correction=None)

        frame_indices = self.frame_indices[slice(*frame_range)]
        with self:
            frames = self.read_frames(frame_indices=frame_indices, apply_corrections=True, xarray=False)

        general_background_correction = xr.DataArray(np.zeros((self.number_of_illuminations, self.number_of_channels)),
                                                      dims=('illumination', 'channel'))

        for illumination, channel in itertools.product(self.illumination_indices_in_movie,
                                                       np.array(self.channel_indices)):
            frame_indices_subset = (self.illumination_index_per_frame[frame_indices] == illumination).frame
            average_image = frames[frame_indices_subset, channel].mean(axis=0)

            correction = determine_single_value_background_correction(average_image, method)#, flatfield, darkfield)
            general_background_correction[dict(illumination=illumination, channel=channel)] = correction

        add_configuration_to_dataarray(general_background_correction, Movie.determine_general_background_correction,
                                       locals(), units='a.u.') # TODO: Link to units in movie metadata?
        self.dataset.set_variables(general_background_correction=general_background_correction)

    def determine_temporal_background_correction(self, method='median', use_existing=False):
        from papylio.movie.background_correction import determine_temporal_background_correction
        #Todo: pass method kwargs
        if use_existing and 'temporal_background_correction' in self.corrections:
            return

        # self.save_corrections(temporal_illumination_correction=None,
        #                       temporal_background_correction=None,
        #                       spatial_background_correction=None,
        #                       general_background_correction=None)

        frames = self.read_frames(frame_indices=None, apply_corrections=True, xarray=False)

        temporal_background_correction = xr.DataArray(np.zeros((self.number_of_frames, self.number_of_channels)),
                                                      dims=('frame', 'channel'))

        for illumination, channel in itertools.product(self.illumination_indices_in_movie, np.array(self.channel_indices)):

            frame_indices_subset = (self.illumination_index_per_frame==illumination).frame
            frames_subset = frames[frame_indices_subset, channel]

            correction = determine_temporal_background_correction(frames_subset, method)#, flatfield, darkfield)
            temporal_background_correction[dict(frame=frame_indices_subset, channel=channel)] = correction

        add_configuration_to_dataarray(temporal_background_correction, Movie.determine_temporal_background_correction,
                                       locals(), units='a.u.') # TODO: Link to units in movie metadata?

        self.dataset.set_variables(temporal_background_correction=temporal_background_correction)

    def determine_spatial_background_correction(self, method='median_filter', frame_range=(0, 20), use_existing=False,
                                                **kwargs):
        from papylio.movie.background_correction import determine_spatial_background_correction
        if use_existing and 'spatial_background_correction' in self.corrections:
            return

        # self.save_corrections(spatial_background_correction=None, general_background_correction=None)

        frame_indices = self.frame_indices[slice(*frame_range)]#.values
        with self:
            frames = self.read_frames(frame_indices=frame_indices, apply_corrections=True, xarray=False)

        spatial_background_correction = xr.DataArray(np.zeros((self.number_of_illuminations,) + frames.shape[1:]),
                                                     dims=('illumination', 'channel', 'y', 'x'))

        for illumination, channel in itertools.product(self.illumination_indices_in_movie,
                                                       np.array(self.channel_indices)):
            frame_selection = (self.illumination_index_per_frame[frame_indices] == illumination).values
            average_image = frames[frame_selection, channel].mean(axis=0)

            correction = determine_spatial_background_correction(average_image, method, **kwargs)
            spatial_background_correction[dict(illumination=illumination, channel=channel)] = correction

        add_configuration_to_dataarray(spatial_background_correction, Movie.determine_spatial_background_correction,
                                       locals(), units='a.u.') # TODO: Link to units in movie metadata?

        self.dataset.set_variables(spatial_background_correction=spatial_background_correction)

    def clear_corrections(self):
        self.dataset.clear_variables('correction')

# # @njit
    def apply_corrections(self, frames, frame_indices):
        illumination_indices = self.illumination_index_per_frame[frame_indices]
        frames = frames.astype(np.float32)
        corrections = self.corrections
        for illumination_index in np.unique(illumination_indices):
            frame_indices_with_illumination = np.array(illumination_indices == illumination_index)

            if 'darkfield_correction' in corrections:
                frames[frame_indices_with_illumination] -= corrections.darkfield_correction.values[None, illumination_index]

            if 'flatfield_correction' in corrections:
                frames[frame_indices_with_illumination] /= corrections.flatfield_correction.values[None, illumination_index]

            if 'temporal_illumination_correction' in corrections:
                frames[frame_indices_with_illumination] /= \
                    corrections.temporal_illumination_correction.values[frame_indices][frame_indices_with_illumination, None, None, None]

            if 'temporal_background_correction' in corrections:
                frames[frame_indices_with_illumination] -= \
                    corrections.temporal_background_correction.values[frame_indices][frame_indices_with_illumination, :, None, None]

            if 'spatial_background_correction' in corrections:
                frames[frame_indices_with_illumination] -= corrections.spatial_background_correction.values[None,
                                                           illumination_index, :, :, :]

            if 'general_background_correction' in corrections:
                frames[frame_indices_with_illumination] -= corrections.general_background_correction.values[None, illumination_index, :, None, None]

        return frames

    def show_correction(self, correction_name, save=True, **kwargs):
        # TODO: Make show_single_image function that can handle multiple channels and illuminations
        correction = self.corrections[correction_name]
        number_of_illuminations = len(correction.illumination)
        number_of_channels = len(correction.channel)
        # figure, axes = plt.subplots(1, number_of_channels * number_of_illuminations + 1, gridspec_kw=dict(width_ratios=(2,)*number_of_channels*number_of_illuminations + (0.15,)),
                                    # figsize=(2*number_of_channels*number_of_illuminations+0.15, 4), layout='tight')
        figure, axes = plt.subplots(1, number_of_channels * number_of_illuminations, figsize=(2*number_of_channels*number_of_illuminations+0.15, 4), layout='tight')
        for illumination_index, illumination in enumerate(correction.illumination):
            # axes[i].axis('off')
            # image = axes[i].imshow(self.flatten_channels(correction.sel(illumination=illumination_index)), **kwargs)
            show_single_image(correction.sel(illumination=illumination), figure=figure, axes=axes[illumination_index*number_of_channels:(illumination_index+1)*number_of_channels], imshow_configuration=kwargs)
            for channel_index, channel in enumerate(correction.channel):
                axes[illumination_index*number_of_channels + channel_index].set_title(f'Illumination {illumination.item()}\nChannel {channel.item()}', fontsize=8)

        # cax = axes[-1]
        # figure.colorbar(image, aspect=50, cax=cax)
        # cax.set_ylabel('Intensity (a.u.)')
        # if correction_name == 'flatfield_correction':
        #     cax.set_ylabel('Correction factor')
        #
        # # cax.axes.ticklabel_format(scilimits=(0, 0))
        # for spine in cax.spines.values():
        #     spine.set_visible(False)

        figure.suptitle(f'{self.name} - {correction_name}', fontsize=8)

        if save:
            figure.savefig(self.filepath.with_name(f'{self.name} - {correction_name}.png'), bbox_inches='tight')


def make_colour_map(colour, N=256):
    """Create a matplotlib colormap for the specified color.

    Creates a linear colormap transitioning from black to the specified color.

    Parameters
    ----------
    colour : str
        Color name: 'red', 'green', 'blue', or 'grey'
    N : int, optional
        Number of color levels in the map (default: 256)

    Returns
    -------
    matplotlib.colors.ListedColormap
        Colormap object for use with matplotlib
    """
    values = np.zeros((N, 3))
    if colour == 'grey':
        values[:, 0] = values[:, 1] = values[:, 2] = np.linspace(0, 1, N)
    elif colour == 'red':
        values[:, 0] = np.linspace(0, 1, N)
    elif colour == 'green':
        values[:, 1] = np.linspace(0, 1, N)
    elif colour == 'blue':
        values[:, 2] = np.linspace(0, 1, N)
    else:
        values[:, 0] = values[:, 1] = values[:, 2] = np.linspace(0, 1, N)

    return ListedColormap(values)

def expand_axes(frames, expand_into, from_axes=-1, to_axes=None, new_axes_positions=[], inverse=False, squeeze=False):
    """Expand/split array axes along specified dimensions.

    Splits frames along specified axes into multiple sub-arrays, useful for
    separating multi-channel or multi-frame data stored in single dimensions.

    Parameters
    ----------
    frames : np.ndarray
        Input array to expand
    expand_into : int or tuple of int
        Target sizes for expansion
    from_axes : int or tuple of int, optional
        Source axis/axes to expand from (default: -1)
    to_axes : int, tuple of int, or None, optional
        Target axis/axes to expand to (default: None)
    new_axes_positions : list, optional
        Positions for new axes (default: [])
    inverse : bool, optional
        If True, perform inverse operation (collapse instead of expand) (default: False)
    squeeze : bool, optional
        If True, remove singleton dimensions (default: False)

    Returns
    -------
    np.ndarray
        Expanded array with separated dimensions
    """
    if isinstance(expand_into, int):
        expand_into = (expand_into,)
    if isinstance(from_axes, int):
        from_axes = (from_axes,)
    if isinstance(to_axes, int) or to_axes is None:
        to_axes = (to_axes,) * len(from_axes)

    from_axes = list(from_axes)
    to_axes = list(to_axes)

    if inverse:
        expand_into = expand_into[::-1]
        from_axes, to_axes = to_axes[::-1], from_axes[::-1]

    ndim = frames.ndim

    # new_axes_created = 0
    for i, (from_axis, to_axis) in enumerate(zip(from_axes, to_axes)):
        # if from_axis is None:
        #     from_axes[i] = ndim-1
        if from_axis < 0:
            from_axes[i] = range(ndim)[from_axis]
        #
        # if to_axis is None:
        #     # if combine_new_axes and new_axes_created > 0:
        #     #     to_axes[i] = ndim
        #     # else:
        #     new_axes_positions.append(ndim)
        #     new_axes_created += 1
        if -ndim <= to_axis < 0:
            to_axes[i] = range(ndim)[to_axis]

        elif to_axis < -ndim:  # or to_axis > ndim-1:
            if to_axis not in new_axes_positions:
                new_axes_positions.append(to_axis)
            if to_axis < 0:
                to_axes[i] = ndim + new_axes_positions.index(to_axis)

            # to_axes[i] = None
            # new_axes_created += 1

    for i, (n, from_axis, to_axis) in enumerate(zip(expand_into, from_axes, to_axes)):
        # if frames.shape[-1] % n > 0:
        #     raise ValueError('Cannot split into equal parts')
        if to_axis > frames.ndim - 1:
            frames = np.moveaxis(frames, from_axis, -1)
            frames = frames.reshape(*frames.shape[:-1], n, frames.shape[-1] // n)
            frames = np.moveaxis(frames, -1, from_axis)
        elif inverse:
            frames = np.moveaxis(frames, [from_axis, to_axis], [-2, -1])
            frames = frames.reshape(*frames.shape[:-2], frames.shape[-2] // n, frames.shape[-1] * n)
            frames = np.moveaxis(frames, [-2, -1], [from_axis, to_axis])
        else:
            frames = np.moveaxis(frames, [from_axis, to_axis], [-1, -2])
            frames = frames.reshape(*frames.shape[:-2], frames.shape[-2] * n, frames.shape[-1] // n)
            frames = np.moveaxis(frames, [-1, -2], [from_axis, to_axis])

    if inverse and squeeze:
        for from_axis in np.sort(np.unique(from_axes))[::-1]:
            if frames.shape[from_axis] <= 1:
                frames = frames.squeeze(axis=from_axis)
        # frames = np.moveaxis(frames, from_axis, -1)

    if new_axes_positions:
        frames = np.moveaxis(frames, -np.arange(len(new_axes_positions))[::-1] - 1, new_axes_positions)

    # Test code
    # start = time.time()
    # a = np.stack(np.split(frames, 2, axis=2), axis=-1)
    # b = np.concatenate(np.split(a, 2, axis=1), axis=-1)
    # print(time.time() - start)
    #
    # start = time.time()
    # bb = split_image_channels(frames, (2, 2), axes=(1, 2), combine_new_axes=False)
    # print(time.time() - start)

    return frames

def show_single_image(image, figure=None, axes=None, imshow_configuration=None):

    if axes is None:
        if figure is None:
            figure = plt.figure()
    else:
        figure = axes.flatten()[0].figure

    if len(figure.axes) == 0:
        axes = figure.subplots(1, image.shape[0], sharex=True, sharey=True, squeeze=False)

    figure.set_layout_engine('compressed')

    if imshow_configuration is None:
        imshow_configuration = {}

    vmin, vmax = np.nanpercentile(image, [1, 99])
    imshow_configuration = {**{'vmin': vmin, 'vmax': vmax}, **imshow_configuration}

    for i, (im, axis) in enumerate(zip(image, axes.flatten())):
        axis.imshow(im, **imshow_configuration)
        axis.set_title(str(image.channel[i].item()).capitalize())
        axis.set_xlabel('x')# + unit_string)
        if i > 0:
            axis.tick_params(left=False, bottom=True, labelleft=False, labelbottom=True)
        else:
            axis.set_ylabel('y')  # ['+unit_string+']')

    return figure, axes

# from collections.abc import Mapping
#
# @dataclass(frozen=True)
# class ImageConfiguration(Mapping):
#     frames: object = slice(0, 20)
#     channels: tuple | str | None = None
#     illuminations: tuple | str | None = None
#     projection: str | None = "average"
#     apply_corrections: bool = True
#     overlay_channels: bool = False
#     flatten_channels: bool = False
#
#     def __post_init__(self):
#         if self.channels is not None:
#             if isinstance(self.channels, str):
#                 channels = (self.channels,)
#             else:
#                 channels = tuple(self.channels)
#
#             object.__setattr__(self, "channels", channels)
#
#         if self.illuminations is not None:
#             if isinstance(self.illuminations, str):
#                 illuminations = (self.illuminations,)
#             else:
#                 illuminations = tuple(self.illuminations)
#
#             object.__setattr__(self, "illuminations", illuminations)
#
#         if self.projection not in {None, "average", "maximum"}:
#             raise ValueError(
#                 f"Unknown projection: {self.projection}"
#             )
#
#     # def __getitem__(self, key):
#     #     return getattr(self, key)
#     #
#     # def __iter__(self):
#     #     return iter(self.__dataclass_fields__)
#     #
#     # def __len__(self):
#     #     return len(self.__dataclass_fields__)
#
#     def to_filename(self):
#         """Construct standardized filename from base name and image metadata.
#
#         Parameters
#         ----------
#         filename : str
#             Base filename
#         fov_index : int, optional
#             Field of view index (default: None)
#         projection_image_configuration : keyword arguments
#
#         Returns
#         -------
#         str
#             Formatted filename with metadata embedded
#         """
#
#         # image_configuration = get_default_parameters(Movie.make_image) | self
#
#         # # if 'fov_info' in self.__dict__.keys() and self.fov_info: # Or hasattr(self, 'fov_info')
#         # if fov_index is not None:
#         #     # filename += f'_fov{self.fov_info["fov_chosen"]:03d}'
#         #     filename += f'_fov{fov_index:03d}'
#
#         identifier = ''
#
#         if self.projection is not None:
#             identifier += '_' + self.projection[:3]
#
#         if isinstance(self.frames, slice) or isinstance(self.frames, range):
#             start = "0" if self.frames.start is None else self.frames.start
#             stop = "end" if self.frames.stop is None else self.frames.stop
#             step = '' if self.frames.step in (None, 1) else f'-{self.frames.step}'
#             identifier += f'_f{start}-{stop}{step}'
#         else:
#             identifier += f'_f-custom'
#
#         if self.channels is not None:  # and self.number_of_illuminations_in_movie > 1:
#             # channels = Movie.get_channel_indices_from_names(channels)
#             identifier += f'_c-{''.join(channel + '+' for channel in self.channels)}'[:-1]
#
#         if self.illuminations is not None:  # and self.number_of_illuminations_in_movie > 1:
#             # illuminations = Movie.get_illuminations_indices_from_names(illuminations)
#             identifier += f'_i-{''.join(illumination + '+' for illumination in self.illuminations)}'[:-1]
#
#         if not self.apply_corrections:
#             identifier += '_raw'
#
#         if self.overlay_channels:
#             identifier += '_overlay'
#
#         return identifier


    # @classmethod
    # def from_filename(cls, filename):
    #     """Extract image metadata from filename using regex patterns.
    #
    #     Parses standardized filename format to extract FOV index, projection type,
    #     frame range, illumination index, and correction flags.
    #
    #     Parameters
    #     ----------
    #     filename : str
    #         Image filename to parse
    #
    #     Returns
    #     -------
    #     dict
    #         Dictionary containing extracted image metadata
    #
    #     Notes
    #     -----
    #     Filename format patterns recognized:
    #     - _fov{N}: Field of view index
    #     - _ave/_max: Projection type
    #     - _f{start}-{end}-{interval}: Frame range
    #     - _i{N}: Illumination index
    #     - _raw: Indicates raw (uncorrected) image
    #     """
    #     image_info = {}
    #
    #     # fov_index_result = re.search(r'(?<=_fov)\d*(?=[_.])', filename)
    #     # if fov_index_result is not None:
    #     #     image_info['fov_index'] = int(fov_index_result.group())
    #
    #     if '_ave' in filename:
    #         image_info['projection'] = 'average'
    #     elif '_max' in filename:
    #         image_info['projection'] = 'maximum'
    #
    #     frame_start = re.search(r'(?<=_f)\d*(?=[-])', filename)
    #     if frame_start is not None:
    #         frame_end = re.search(rf'(?<=_f{frame_start.group()}-)\d*(?=[-_.])', filename)
    #         frame_interval = re.search(rf'(?<=_f{frame_start.group()}-{frame_end.group()}-)\d*(?=[_.])', filename)
    #         if frame_end is not None:
    #             frame_range = (int(frame_start.group()), int(frame_end.group()))
    #         else:
    #             raise ValueError('Invalid filename')
    #         if frame_interval is not None:
    #             frame_range += (int(frame_interval.group()),)
    #         image_info['frame_range'] = frame_range
    #
    #     illumination_result = re.search(r'(?<=_i)\d*(?=[_.])', filename)
    #     if illumination_result is None:
    #         image_info['illumination_index'] = None  # list(self.illumination_indices.values)
    #     else:
    #         image_info['illumination_index'] = int(illumination_result.group())
    #
    #     channel_result = re.search('(?<=_c)\d*(?=[_.])', filename)
    #     if channel_result is None:
    #         image_info['channel_indices'] = list(self.channel_indices.values)
    #     else:
    #         image_info['channel_indices'] = int(channel_result.group())
    #
    #     # fov_index = re.search('(?<=_fov)\d*(?=[_.])', filename)
    #     # if fov_index is not None:
    #     #     fov_index = int(fov_index)
    #     #     image_info['fov_index'] = fov_index
    #
    #     illumination_result = re.search('_raw', filename)
    #     if illumination_result is None:
    #         image_info['apply_corrections'] = True
    #     else:
    #         image_info['apply_corrections'] = False
    #
    #     overlay_result = re.search('_overlay', filename)
    #     if overlay_result is None:
    #         image_info['overlay_channels'] = False
    #     else:
    #         image_info['overlay_channels'] = True
    #
    #     return image_info