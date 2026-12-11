"""Trace extraction utilities.

Provides helpers to create Gaussian masks, extract per-molecule intensity traces
from movies, and perform simple illumination correction estimations.
"""

import PIL.ImageFilter
import numpy as np
import xarray as xr
from tqdm.auto import tqdm
import dask_image.ndfilters
import scipy.ndimage

def make_gaussian_mask(size, offsets, sigma=1.291):
    """Create normalized 2D Gaussian masks for subpixel offsets.

    Parameters
    ----------
    size : int
        Size of the square mask (pixels)
    offsets : xarray.DataArray
        Per-peak subpixel offsets with dims ('molecule','channel','y','x') or similar
    sigma : float, optional
        Gaussian sigma used for the mask (default: 1.291)

    Returns
    -------
    xarray.DataArray
        Gaussian masks normalized so that the masked PSF preserves photon counts
    """
    # TODO: Explain calculation in docstring
    # TODO: Check that offsets have dim "x" and "y" instead of b"x" and b"y"
    # It is to keep the photon number the same after applying the mask.
    # If there is a PSF of N photons, which is nothing but a 2D Gauss function with given sigma and amplitude,
    # the sum of the pixel is N. The idea is that the pixel sum should be the same after applying the mask.
    # The normalization factor is calculated to compensate the amplitude of 2D Gaussian after applying the mask.
    # The normalization factor should be different for different PSF size (i.e. different magnification or setup).
    # So N = sum(mask * (psf_single_photon*N)), and so sum(mask*psf_single_photon)
    # Both the mask and the psf are 2d Gaussians
    import xarray as xr
    roi = xr.DataArray(np.mgrid[0:size,0:size]-size//2, dims=('dimension','y','x'), coords={'dimension': ['y', 'x']})
    masks = np.exp(-((roi - offsets) ** 2).sum('dimension') / sigma**2 / 2).transpose('molecule','channel','y','x')
    psfs_single_photon = masks/masks.sum(dim=('x', 'y'))
    norm_factors = (masks*psfs_single_photon).sum(dim=('x','y'))
    masks = masks/norm_factors
    return masks

def extract_traces(movie, coordinates, mask_size, neighbourhood_size=11):
    """Extract per-molecule intensity time traces from a Movie given coordinates.

    Parameters
    ----------
    movie : papylio.movie.Movie
        Movie object providing frame access
    coordinates : xarray.DataArray
        Coordinates with dims ('molecule','channel','y','x') or similar
    mask_size : float
        Sigma of Gaussian mask used for weighted extraction
    neighbourhood_size : int
        Size of the ROI (pixels) around each coordinate to sum

    Returns
    -------
    xarray.DataArray
        Intensity array with dims ('molecule','channel','frame')
    """
    # go through all images, extract donor and acceptor signal
    # TODO: Process the movie in chunks
    # TODO: Make sure the corretions are not reloaded for each chunk,
    #  for example by loading them once at the with statement or by keeping recent variables in the cache/memmory

    coordinates['dimension'] = coordinates.dimension.astype('U')
    with movie:
        movie.read_metadata()

        if movie.number_of_frames > 500:
            all_frames_in_memory = False
        else:
            all_frames_in_memory = True

        intensity = xr.DataArray(np.empty((len(coordinates.molecule), len(coordinates.channel), movie.number_of_frames)),
                                 dims=['molecule', 'channel', 'frame'],
                                 coords=coordinates.drop_vars('dimension').coords, name='intensity')

        # background_correction = xr.DataArray(np.empty((len(coordinates.molecule), len(coordinates.channel), movie.number_of_frames)),
        #                          dims=['molecule', 'channel', 'frame'],
        #                          coords=coordinates.drop_vars('dimension').coords, name='background_correction')

        # channel_offsets = xr.DataArray(np.vstack([channel.origin for channel in movie.channels]),
        #                                dims=('channel', 'dimension'),
        #                                coords={'channel': [channel.index for channel in movie.channels],
        #                                        'dimension': ['x', 'y']}) # TODO: Move to Movie
        # coordinates = coordinates - channel_offsets

        # if background is None:
        #     background = xr.DataArray(dims=['molecule','channel'], coords={'molecule': coordinates.molecule, 'channel': coordinates.channel})

        offsets = coordinates % 1
        twoD_gaussians = make_gaussian_mask(size=neighbourhood_size, offsets=offsets, sigma=mask_size)

        coordinates_floored = (coordinates // 1).astype(int)

        roi_indices_general = xr.DataArray(np.mgrid[:neighbourhood_size, :neighbourhood_size] - neighbourhood_size // 2,
                                           dims=('dimension', 'y', 'x'),
                                           coords={'dimension': ['y', 'x']})#.transpose()

        roi_indices = coordinates_floored + roi_indices_general

        # if correct_illumination:
        #     illumination_correction = IlluminationCorrection(movie.number_of_frames,
        #                                                      filter_function=scipy.ndimage.minimum_filter,
        #                                                      size=15, mode='wrap')

        # background_per_frame = background.sel(illumination=movie.illumination)
        # background_correction[:] = weighed_background(background_per_frame, twoD_gaussians).transpose((1,2,0))

        if all_frames_in_memory:
            frames = movie.read_frames(xarray=False, flatten_channels=False)#.astype('uint16')

        oneD_indices = roi_indices[:]
        oneD_indices = (oneD_indices.sel(dimension='y') * movie.channel_width + oneD_indices.sel(dimension='x'))
        for channel_index in range(1, movie.number_of_channels):
            oneD_indices[:, channel_index, ...] += movie.channel_width * movie.channel_height * channel_index
        oneD_indices = oneD_indices.stack(peak=('molecule','channel')).stack(i=('y', 'x'))

        for frame_index in tqdm(range(movie.number_of_frames), desc=movie.name, leave=True):  # self.number_of_frames also works for pm, len(self.movie_file_object.filelist) not
            # print(frame_number)
            # if frame_number % 13 == 0:
            #     sys.stdout.write(f'\r   Frame {frame_number} of {movie.number_of_frames}')

            # image = movie.read_frame(frame_index, xarray=False, flatten_channels=True).astype('uint16')
            if all_frames_in_memory:
                image = frames[frame_index]
            else:
                image = movie.read_frame(frame_index, xarray=False, flatten_channels=True)#.astype('uint16')
            frame = xr.DataArray(image, dims=('channel','y','x')) #TODO: Perhaps put this in read_frame (or make this faster in read_frame)

            # TODO: Proper background subtraction

            # if correct_illumination:
            #     illumination_correction.add_frame(frame_index, frame)
            #     # TODO: Determine how illumination correction is dependent on background

            # if 'illumination' in background.dims:
            #     # TODO: Make this work properly and rename illumination in Movie
            #     # Do background subtraction on entire frame instead???
            #     frame_background = background.sel(illumination=movie.illumination.sel(frame=frame_index))
            #     # frame_background = background[frame_number % number_illumination]
            # else:
            #     frame_background = background

            #intensity[:, :, frame_index] = extract_intensity_from_frame(frame, background, roi_indices, twoD_gaussians)
            # intensity[:, :, frame_index] = extract_intensity_from_frame(frame, frame_background, oneD_indices, twoD_gaussians)
            intensity[:, :, frame_index] = extract_intensity_from_frame(frame, oneD_indices, twoD_gaussians)


        # sys.stdout.write(f'\r   Frame {frame_number+1} of {movie.number_of_frames}\n')
        # dataset = intensity.to_dataset()
        # dataset['intensity_raw'] = dataset.intensity.copy()

        # if correct_illumination:
        #     dataset['illumination_correction'] = illumination_correction.illumination_correction
        #     dataset['intensity'] *= dataset['illumination_correction']

        # dataset['background_correction'] = background_correction
        # dataset['intensity'] -= dataset['background_correction'].sel(frame=0, drop=True)

    return intensity

# def extract_intensity_from_frame(frame, background, roi_indices, twoD_gaussians):
#     intensities = frame.sel(x=roi_indices.sel(dimension='x'), y=roi_indices.sel(dimension='y'))
#     intensities = intensities - background
#     weighted_intensities = intensities * twoD_gaussians
#     intensity_in_frame = weighted_intensities.sum(dim=('x', 'y'))
#     return intensity_in_frame

# A ufunc is probably better here
# def extract_intensity_from_frame(frame, background, roi_indices, twoD_gaussians):
#     intensities = frame.values[roi_indices.values[:,:,1,:,:], roi_indices.values[:,:,0,:,:]]
#     intensities = intensities - background.values[:,:,None,None]
#     weighted_intensities = intensities * twoD_gaussians.values
#     intensity_in_frame = weighted_intensities.sum(axis=(2,3))
#     return intensity_in_frame

def extract_intensity_from_frame(frame, oneD_indices, twoD_gaussians):  # extract traces
    """Compute weighted intensities for all peaks from a single frame.

    Parameters
    ----------
    frame : xarray.DataArray
        2D frame image with dims ('y','x')
    oneD_indices : xarray.DataArray
        Precomputed flattened indices into the frame for each ROI
    twoD_gaussians : xarray.DataArray
        Gaussian masks matching the ROIs (molecule, channel, y, x)

    Returns
    -------
    np.ndarray
        Array of shape (molecule, channel) with summed weighted intensities
    """
    intensities = frame.values.take(oneD_indices.values).reshape(twoD_gaussians.shape)
    # intensities = intensities - background.values[:,:,None,None]
    weighted_intensities = intensities * twoD_gaussians.values
    intensity_in_frame = weighted_intensities.sum(axis=(2,3))
    return intensity_in_frame

def weighed_background(background, twoD_gaussians):
    """Compute weighted background intensity for each ROI using gaussian masks.

    Parameters
    ----------
    background : xarray.DataArray
        Background image (illumination or per-frame) with dims ('illumination','channel','y','x')
    twoD_gaussians : xarray.DataArray
        Masks with dims ('molecule','channel','y','x')

    Returns
    -------
    np.ndarray
        Weighted background intensity per molecule/channel/frame
    """
    weighed_background_intensity = background.values[:, :, :, None, None] * twoD_gaussians.values[None, :, :, :, :]
    return weighed_background_intensity.sum(axis=(3, 4))

class IlluminationCorrection:
    """Simple accumulator to estimate and provide per-frame illumination correction.

    Usage:
        ic = IlluminationCorrection(number_of_frames)
        for i, frame in enumerate(frames):
            ic.add_frame(i, frame)
        correction = ic.illumination_correction
    """
    # In time
    def __init__(self, number_of_frames, filter_function=scipy.ndimage.minimum_filter, **kwargs):
        self.filter_function = filter_function
        self.filter_kwargs = kwargs
        self._illumination_correction = np.empty(number_of_frames)

    def add_frame(self, index, frame):
        """Add frame intensities to illumination correction accumulator."""
        filtered_frame = self.filter_function(np.array(frame), **self.filter_kwargs)
        self._illumination_correction[index] = filtered_frame.sum()

    @property
    def illumination_correction(self):
        """Return normalized illumination correction factors."""
        correction = self._illumination_correction.max() / self._illumination_correction
        return xr.DataArray(correction, dims=('frame',), name='illumination_correction')



# def illumination_intensity_from_frames(frames=None, filter_neighbourhood_size=15):
#     if frames is None:
#         frames = self.movie.read_frames_raw()
#
#     if not frames.chunks:
#         filtered_images = minimum_filter(frames, size=(1, 1, filter_neighbourhood_size, filter_neighbourhood_size))
#     else:
#         filtered_images = dask_image.ndfilters.minimum_filter(frames.data, size=(1, 1, filter_neighbourhood_size, filter_neighbourhood_size))
#
#     filtered_images = xr.DataArray(filtered_images, coords=frames.coords, name='illumination_correction')
#     illumination_intensity = filtered_images.sum(dim=('x','y'))
#     illumination_correction = (illumination_intensity.max(dim='frame') / illumination_intensity).T
#     # illumination_correction = illumination_correction.reset_index('frame', drop=True)
#     illumination_correction.to_netcdf(self.absoluteFilePath.with_suffix('.nc'), engine='h5netcdf', mode='a')