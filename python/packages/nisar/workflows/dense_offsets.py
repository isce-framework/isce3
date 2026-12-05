'''
Wrapper for dense offsets
'''

import pathlib
import time

import journal
import numpy as np
import isce3
import pycuampcor
from nisar.products.readers import SLC
from nisar.workflows.helpers import copy_raster, get_cfg_freq_pols
from nisar.workflows.yaml_argparse import YamlArgparse
from nisar.workflows.dense_offsets_runconfig import \
    DenseOffsetsRunConfig


def get_ampcor_slc(hdf5_file, freq, pol, lines_per_block, copy_path):
    '''
    Get the RSLC image for Ampcor: the HDF5 dataset, read directly by
    pycuampcor, or a memory mappable (ENVI) complex64 copy of a complex32
    dataset

    Parameters
    ----------
    hdf5_file: str
        Path to the RSLC HDF5 file
    freq: str
        Frequency band ('A' or 'B')
    pol: str
        Polarization
    lines_per_block: int
        Lines per block to copy the RSLC dataset
    copy_path: str
        Path to the memory mappable copy, if needed

    Returns
    -------
    str
        The image name for Ampcor: HDF5:<file>:<dataset>, or copy_path
    '''
    if not pycuampcor.has_hdf5:
        err_str = ('pycuampcor is built without HDF5 support and cannot read '
                   'the RSLC datasets; install pycuampcor with HDF5 '
                   '(e.g., from conda-forge)')
        journal.error('dense_offsets.get_ampcor_slc').log(err_str)
        raise RuntimeError(err_str)
    slc = SLC(hdf5file=hdf5_file)
    # pycuampcor reads float32 (complex64) datasets, not float16 (complex32)
    if not slc.is_dataset_complex32(freq, pol):
        return f'HDF5:{hdf5_file}:/{slc.slcPath(freq, pol)}'
    copy_raster(hdf5_file, freq, pol, lines_per_block, copy_path,
                file_type='ENVI')
    return copy_path


def run(cfg: dict):
    '''
    Run dense offsets
    '''

    # Pull parameters from cfg
    ref_hdf5 = cfg['input_file_group']['reference_rslc_file']
    sec_hdf5 = cfg['input_file_group']['secondary_rslc_file']
    scratch_path = pathlib.Path(cfg['product_path_group']['scratch_path'])
    offset_params = cfg['processing']['dense_offsets']

    # Get coregistered SLC path
    coregistered_slc_path = pathlib.Path(offset_params['coregistered_slc_path'])

    info_channel = journal.info('dense_offsets.run')
    info_channel.log('Start dense offsets estimation')

    # Check GPU use
    use_gpu = isce3.core.gpu_check.use_gpu(cfg['worker']['gpu_enabled'],
                                           cfg['worker']['gpu_id'])

    if use_gpu:
        # Set current CUDA device
        device = isce3.cuda.core.Device(cfg['worker']['gpu_id'])
        isce3.cuda.core.set_device(device)

    # Looping over frequencies and polarizations
    t_all = time.time()

    for freq, _, pol_list in get_cfg_freq_pols(cfg):
        offset_scratch = scratch_path / f'dense_offsets/freq{freq}'

        for pol in pol_list:
            # Set output directory and output filenames
            out_dir = offset_scratch / pol
            out_dir.mkdir(parents=True, exist_ok=True)

            # Reference SLC: the HDF5 dataset, or a memory mappable copy
            ref_raster_path = get_ampcor_slc(
                ref_hdf5, freq, pol, offset_params['lines_per_block'],
                str(out_dir / 'reference.slc'))

            # If running insar.py, a memory mappable second raster has been
            # created in the previous step (resample slc). If secondary raster
            # is extracted from HDF5 file, read the HDF5 dataset directly or
            # make a memory mappable copy
            if coregistered_slc_path.is_file():
                sec_raster_path = get_ampcor_slc(
                    sec_hdf5, freq, pol, offset_params['lines_per_block'],
                    str(out_dir / 'secondary.slc'))
            else:
                 sec_raster_path = str(coregistered_slc_path /
                                       f'coarse_resample_slc/freq{freq}/{pol}/coregistered_secondary.slc')

            # Create the Ampcor object from the images, the output files
            # (flat binaries, with ENVI headers) and the dense offsets
            # parameters; pycuampcor reads the image sizes and computes the
            # grid of the windows not set (start pixels, numbers of windows)
            ampcor = pycuampcor.create(
                use_gpu=use_gpu, deviceID=cfg['worker']['gpu_id'],
                margin=offset_params['margin'] or 0, output_headers=True,
                referenceImageName=ref_raster_path,
                secondaryImageName=sec_raster_path,
                **get_ampcor_outputs(out_dir),
                **get_ampcor_params(offset_params))
            set_gross_offsets_file(ampcor, offset_params)

            # Run dense offsets
            ampcor.runAmpcor()

    t_all_elapsed = time.time() - t_all
    info_channel.log(
        f"Successfully ran dense_offsets in {t_all_elapsed:.3f} seconds")


# The dense offsets and offsets product parameters of the runconfig, and the
# names of the pycuampcor parameters (the options, e.g., deramping_method, are
# given by name)
AMPCOR_PARAMETERS = {
    'window_range': 'windowSizeWidth',
    'window_azimuth': 'windowSizeHeight',
    'half_search_range': 'halfSearchRangeAcross',
    'half_search_azimuth': 'halfSearchRangeDown',
    'skip_range': 'skipSampleAcross',
    'skip_azimuth': 'skipSampleDown',
    'start_pixel_range': 'referenceStartPixelAcrossStatic',
    'start_pixel_azimuth': 'referenceStartPixelDownStatic',
    'offset_width': 'numberWindowAcross',
    'offset_length': 'numberWindowDown',
    'cross_correlation_domain': 'algorithm',
    'cross_correlation_workflow': 'workflow',
    'deramping_method': 'derampMethod',
    'deramping_axis': 'derampAxis',
    'slc_oversampling_factor': 'rawDataOversamplingFactor',
    'correlation_statistics_zoom': 'corrStatWindowSize',
    'correlation_surface_zoom': 'corrSurfaceZoomInWindow',
    'correlation_surface_oversampling_factor': 'corrSurfaceOverSamplingFactor',
    'correlation_surface_oversampling_method': 'corrSurfaceOverSamplingMethod',
    'windows_batch_range': 'numberWindowAcrossInChunk',
    'windows_batch_azimuth': 'numberWindowDownInChunk',
    'cuda_streams': 'nStreams',
    'merge_gross_offset': 'mergeGrossOffset',
}


def get_ampcor_params(cfg):
    '''
    Get the Ampcor parameters from the dense offsets (or offsets product)
    cfg values

    Parameters
    ----------
    cfg: dict
        Dictionary with user-defined dense offsets parameters

    Returns
    -------
    dict
        Ampcor parameters, named as the properties of the Ampcor objects,
        with the constant gross offsets; the parameters not set in cfg keep
        the pycuampcor default values (the grid of the windows: computed
        from the image size, the margin and the search range)
    '''
    params = {name: cfg[key] for key, name in AMPCOR_PARAMETERS.items()
              if cfg.get(key) is not None}

    # Constant gross offsets, raising the margin to their size
    if (cfg.get('use_gross_offsets', True) is not None) and \
            (cfg.get('gross_offset_range') is not None) and \
            (cfg.get('gross_offset_azimuth') is not None):
        params['grossOffsetDown'] = cfg['gross_offset_azimuth']
        params['grossOffsetAcross'] = cfg['gross_offset_range']
    return params


def get_ampcor_outputs(out_dir):
    '''
    Get the output files of Ampcor in a directory

    Parameters
    ----------
    out_dir: pathlib.Path
        Directory of the outputs

    Returns
    -------
    dict
        The output file names, named as the properties of the Ampcor objects
    '''
    return dict(offsetImageName=str(out_dir / 'dense_offsets'),
                grossOffsetImageName=str(out_dir / 'gross_offset'),
                snrImageName=str(out_dir / 'snr'),
                covImageName=str(out_dir / 'covariance'),
                peakValueImageName=str(out_dir / 'correlation_peak'))


def set_gross_offsets_file(ampcor, cfg):
    '''
    Set the gross offsets of each window from the file gross_offset_filepath
    of cfg, if set

    Parameters
    ----------
    ampcor: pycuampcor.PyCuAmpcor or pycuampcor.PyCPUAmpcor
        Ampcor object, set up
    cfg: dict
        Dictionary with user-defined dense offsets parameters
    '''
    if cfg['gross_offset_filepath'] is None:
        return
    ampcor.setVaryingGrossOffset(*read_gross_offsets(
        cfg['gross_offset_filepath'], ampcor.numberWindowDown,
        ampcor.numberWindowAcross))


def read_gross_offsets(filepath, offset_length, offset_width):
    '''
    Read the gross offsets, one (azimuth, range) pair of int32 per window

    Parameters
    ----------
    filepath: str
        Path to the binary file of the gross offsets
    offset_length: int
        Number of windows in azimuth
    offset_width: int
        Number of windows in range

    Returns
    -------
    tuple
        The gross offsets down (azimuth) and across (range), one per window
    '''
    gross_offset = np.fromfile(filepath, dtype=np.int32)
    windows_number = offset_length * offset_width
    if gross_offset.size != 2 * windows_number:
        err_str = "The input gross offset does not match the offset width*offset length"
        journal.error('dense_offsets.read_gross_offsets').log(err_str)
        raise RuntimeError(err_str)
    gross_offset = gross_offset.reshape(windows_number, 2)
    return gross_offset[:, 0], gross_offset[:, 1]


if __name__ == "__main__":
    '''
    Run dense offsets estimation
    '''
    # Load command line args
    dense_offsets_parser = YamlArgparse()
    args = dense_offsets_parser.parse()
    # Get cfg dict from CLI args
    dense_offsets_runconfig = DenseOffsetsRunConfig(args)
    # Run dense offsets
    run(dense_offsets_runconfig.cfg)
