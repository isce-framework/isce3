import pathlib
import time

import isce3
import journal
import numpy as np
import pycuampcor
from isce3.io import HDF5OptimizedReader
from nisar.products.readers import SLC
from nisar.workflows import prepare_insar_hdf5
from nisar.workflows.compute_stats import (compute_stats_real_data,
                                           compute_stats_real_hdf5_dataset)
from nisar.workflows.dense_offsets import (get_ampcor_outputs,
                                          get_ampcor_params,
                                          get_ampcor_slc,
                                          set_gross_offsets_file)
from nisar.workflows.helpers import (get_cfg_freq_pols,
                                     get_ground_track_velocity_product)
from nisar.workflows.offsets_product_runconfig import OffsetsProductRunConfig
from nisar.products.insar.product_paths import ROFFGroupsPaths
from nisar.workflows.yaml_argparse import YamlArgparse
from osgeo import gdal


def run(cfg: dict, output_hdf5: str = None):
    '''
    Wrapper to run offsets product generation
    Parameters
    ----------
    cfg: dict
        Dictionary with user-defined parameters
    output_hdf5: str
        File path to HDF5 ROFF product to store offset layers
    '''

    # Pull parameters from cfg
    ref_hdf5 = cfg['input_file_group']['reference_rslc_file']
    sec_hdf5 = cfg['input_file_group']['secondary_rslc_file']
    scratch_path = pathlib.Path(cfg['product_path_group']['scratch_path'])
    offs_params = cfg['processing']['offsets_product']
    coreg_slc_path = pathlib.Path(offs_params['coregistered_slc_path'])

    # Initialize parameters shared between frequency A and B
    ref_slc = SLC(hdf5file=ref_hdf5)

    # Instantiate ROFF obj to easily access ROFF datasets
    roff_obj = ROFFGroupsPaths()

    # Info channel
    info_channel = journal.info('offsets_product.run')
    info_channel.log('Start offsets product generation')

    # Check if use GPU
    use_gpu = isce3.core.gpu_check.use_gpu(cfg['worker']['gpu_enabled'],
                                           cfg['worker']['gpu_id'])
    if use_gpu:
        device = isce3.cuda.core.Device(cfg['worker']['gpu_id'])
        isce3.cuda.core.set_device(device)

    # Get the slant range and zero doppler time spacing
    ref_radar_grid = ref_slc.getRadarGrid()
    ref_slant_range_spacing = ref_radar_grid.range_pixel_spacing
    ref_zero_doppler_time_spacing = ref_radar_grid.az_time_interval

    t_all = time.time()

    # Generate the ground track velocity file that has the same
    # dimension with frequencyA of the reference RSCL
    output_dir = scratch_path / 'offsets_product'
    dem_file = cfg['dynamic_ancillary_file_group']['dem_file']
    info_channel.log('Produce the ground track velocity product')

    # Pull the slant range and zero doppler time of the ROFF product
    # at frequencyA
    with HDF5OptimizedReader(name=output_hdf5, mode='r', libver='latest', swmr=True) as dst_h5:
        pixel_offsets_path = f'{roff_obj.SwathsPath}/frequencyA/pixelOffsets'
        slant_range = dst_h5[f'{pixel_offsets_path}/slantRange'][()]
        zero_doppler_time = \
            dst_h5[f'{pixel_offsets_path}/zeroDopplerTime'][()]

    ground_track_velocity_file = get_ground_track_velocity_product(ref_slc,
                                                                   slant_range,
                                                                   zero_doppler_time,
                                                                   dem_file,
                                                                   output_dir)

    info_channel.log('Finish producing the ground track velocity product')
    with HDF5OptimizedReader(name=output_hdf5, mode='a', libver='latest', swmr=True) as dst_h5:
        # Loop over frequencies and polarizations
        for freq, _, pol_list in get_cfg_freq_pols(cfg):
            off_scratch = scratch_path / f'offsets_product/freq{freq}'

            for pol in pol_list:
                out_dir = off_scratch / pol
                out_dir.mkdir(parents=True, exist_ok=True)

                # Reference SLC: the HDF5 dataset, or a memory-mappable
                # (ENVI) copy
                ref_path = get_ampcor_slc(ref_hdf5, freq, pol,
                                          offs_params['lines_per_block'],
                                          str(out_dir / 'reference'))

                # Secondary SLC: the HDF5 dataset or a memory mappable copy,
                # or the coregistered SLC
                if coreg_slc_path.is_file():
                    sec_path = get_ampcor_slc(sec_hdf5, freq, pol,
                                              offs_params['lines_per_block'],
                                              str(out_dir / 'secondary'))
                else:
                    sec_path = str(coreg_slc_path /
                                   f'coarse_resample_slc/freq{freq}/{pol}/coregistered_secondary.slc')

                # Offset layers (at least one, checked by the runconfig)
                layer_keys = [key for key in offs_params.keys() if
                              key.startswith('layer')]
                for key in layer_keys:
                    (out_dir / key).mkdir(parents=True, exist_ok=True)

                # Create the Ampcor objects of the layers from the images,
                # the output files (with ENVI headers) and the parameters;
                # pycuampcor reads the image sizes and computes the grid of
                # the windows common to the layers (the smallest window and
                # search range), the windows of each layer centered on it
                layers = pycuampcor.create_layers(
                    [dict(get_layer_params(offs_params[key], key),
                          **get_ampcor_outputs(out_dir / key))
                     for key in layer_keys],
                    use_gpu=use_gpu, deviceID=cfg['worker']['gpu_id'],
                    margin=offs_params['margin'] or 0, output_headers=True,
                    referenceImageName=ref_path, secondaryImageName=sec_path,
                    **get_ampcor_params(offs_params))
                for ampcor in layers:
                    set_gross_offsets_file(ampcor, offs_params)

                # Run Ampcor for all layers and delete the objects after
                pycuampcor.run_layers(layers)
                del ampcor, layers

                for key in layer_keys:
                    layer_scratch_path = out_dir / key
                    pixel_offsets_path = f'{roff_obj.SwathsPath}/frequency{freq}/pixelOffsets'
                    prod_path = f'{pixel_offsets_path}/{pol}/{key}'

                    # Write datasets
                    along_track_offset_ds =  dst_h5[f'{prod_path}/alongTrackOffset']
                    write_along_track_offsets_data(str(layer_scratch_path / 'dense_offsets'),
                               along_track_offset_ds,
                               1, offs_params['lines_per_block'],
                               ground_track_velocity_file,
                               ref_zero_doppler_time_spacing)

                    slant_range_ds = dst_h5[f'{prod_path}/slantRangeOffset']
                    write_slant_range_offsets_data(
                        str(layer_scratch_path / 'dense_offsets'),
                        slant_range_ds,
                        2, offs_params['lines_per_block'],
                        ref_slant_range_spacing)

                    # Write the offsets covariance data
                    _write_offsets_covariance_data(
                        str(layer_scratch_path / 'covariance'),
                        dst_h5[f'{prod_path}/alongTrackOffsetVariance'],
                        dst_h5[f'{prod_path}/slantRangeOffsetVariance'],
                        dst_h5[f'{prod_path}/crossOffsetVariance'],
                        offs_params['lines_per_block'],
                        ground_track_velocity_file,
                        ref_zero_doppler_time_spacing,
                        ref_slant_range_spacing)

                    write_data(str(layer_scratch_path / 'snr'),
                               dst_h5[f'{prod_path}/snr'],
                               1, offs_params['lines_per_block'])
                    write_data(str(layer_scratch_path / 'correlation_peak'),
                               dst_h5[f'{prod_path}/correlationSurfacePeak'],
                               1, offs_params['lines_per_block'])

    t_elapsed = time.time() - t_all
    info_channel.log(
        f"successfully ran offsets product in {t_elapsed:.3f} seconds")

def get_layer_params(layer_cfg, key):
    '''
    Get the Ampcor parameters of an offset layer: the window size and the
    search range

    Parameters
    ----------
    layer_cfg: dict
        Dictionary with the parameters of the layer
    key: str
        Name of the layer (e.g., layer1), for the errors

    Returns
    -------
    dict
        Ampcor parameters of the layer, named as the properties of the
        Ampcor objects
    '''
    keys = ('window_range', 'window_azimuth', 'half_search_range',
            'half_search_azimuth')
    missing = [k for k in keys if layer_cfg.get(k) is None]
    if missing:
        err_str = f"Offset {key}: {', '.join(missing)} not set"
        journal.error('offsets_product.get_layer_params').log(err_str)
        raise ValueError(err_str)
    return get_ampcor_params({k: layer_cfg[k] for k in keys})


def write_along_track_offsets_data(infile, dst_h5_ds, band, lines_per_block,
                                   ground_track_velocity_file,
                                   ref_zero_doppler_time_spacing):
    """
    Write along track offsets data from GDAL raster to HDF5 layer

    Parameters
    ----------
    infile: str
        File path to GDAL-friendly raster from where to read data
    dst_h5_ds: h5py.Dataset
        h5py Dataset where to write the data
    band: int
        Band of infile to read data from
    lines_per_block: int
        Lines per block to read in batch
    ground_track_velocity_file: str
        GDAL-friendly file path of ground track velocity of the radargrid
        generated by the get_geometry_product
    ref_zero_doppler_time_spacing : float
        Zero doppler time spacing of the reference RSLC
    """
    # Get shape of input file (same as output created from prep_insar)
    ds = gdal.Open(infile, gdal.GA_ReadOnly)
    length = ds.RasterYSize
    width = ds.RasterXSize

    # Open the ground track velocity file
    ground_track_velocity_ds = gdal.Open(ground_track_velocity_file,
                                         gdal.GA_ReadOnly)

    lines_per_block = min(length, lines_per_block)
    num_blocks = int(np.ceil(length / lines_per_block))

    # Iterate over available number of blocks
    for block in range(num_blocks):
        line_start = block * lines_per_block
        if block == num_blocks - 1:
            block_length = length - line_start
        else:
            block_length = lines_per_block

        # Get along track offsets, convert to meters, and write to dataset
        # Read in along track offsets as pixels
        ground_track_velocity_data_block = \
            ground_track_velocity_ds.\
                GetRasterBand(1).ReadAsArray(0,
                                             line_start,
                                             width,
                                             block_length)

        data_block = ds.GetRasterBand(band).ReadAsArray(0,
                                                        line_start,
                                                        width,
                                                        block_length)

        # Convert the along track pixel offsets to meters using the equation
        # along_track_offset_in_meters =
        # along_track_offset_in_pixels * ground_track_velocity * zero_doppler_spacing_of_RSLC
        data_block *= ground_track_velocity_data_block \
            * ref_zero_doppler_time_spacing

        dst_h5_ds.write_direct(data_block, dest_sel=
        np.s_[line_start:line_start + block_length, :])

    # Add stats to the along track offsets dataset
    # Try the following codes:
    # ds_as_raster = isce3.io.Raster(f"IH5::ID={dst_h5_ds.id.id}".encode("utf-8"),
    #                                update=True)
    # compute_stats_real_data(ds_as_raster, dst_h5_ds)
    # but failed with this error
    # 'function isce3::io::Raster::Raster(const string&, GDALAccess):
    #   failed to create GDAL dataset from file 'IH5::ID=360287970189643682''
    # Therefore, an independent function compute_stats_real_hdf5_dataset is applied here.
    compute_stats_real_hdf5_dataset(dst_h5_ds)


def write_slant_range_offsets_data(infile, dst_h5_ds, band,
                                   lines_per_block,
                                   slant_range_spacing):
    '''
    Write slant range offsets data from GDAL raster to HDF5 layer as meters
    Parameters
    ----------
    infile: str
        File path to GDAL-friendly raster from where read data
    dst_h5_ds: h5py.Dataset
        h5py Dataset where to write the data
    band: int
        Band of infile to read data from
    lines_per_block: int
        Lines per block to read in batch
    slant_range_spacing: float
        Slant Range Spacing of the reference RSLC
    '''
    # Get shape of input file (same as output created from prep_insar)
    ds = gdal.Open(infile, gdal.GA_ReadOnly)
    length = ds.RasterYSize
    width = ds.RasterXSize

    lines_per_block = min(length, lines_per_block)
    num_blocks = int(np.ceil(length / lines_per_block))

    # Iterate over available number of blocks
    for block in range(num_blocks):
        line_start = block * lines_per_block
        if block == num_blocks - 1:
            block_length = length - line_start
        else:
            block_length = lines_per_block

        # Get range offsets, convert to meters, and write to dataset
        data_block = ds.GetRasterBand(band).ReadAsArray(0,
                                                        line_start,
                                                        width,
                                                        block_length)
        data_block *= slant_range_spacing
        dst_h5_ds.write_direct(data_block, dest_sel=
        np.s_[line_start:line_start + block_length, :])

    # Add stats to the along track offsets dataset
    # Try the following codes:
    # ds_as_raster = isce3.io.Raster(f"IH5::ID={dst_h5_ds.id.id}".encode("utf-8"),
    #                                update=True)
    # compute_stats_real_data(ds_as_raster, dst_h5_ds)
    # but failed with this error
    # 'function isce3::io::Raster::Raster(const string&, GDALAccess):
    #   failed to create GDAL dataset from file 'IH5::ID=360287970189643682''
    # Therefore, an independent function compute_stats_real_hdf5_dataset is applied here.
    compute_stats_real_hdf5_dataset(dst_h5_ds)


def _write_offsets_covariance_data(infile,
                                   along_track_cov_ds,
                                   slant_range_cov_ds,
                                   cross_cov_ds,
                                   lines_per_block,
                                   ground_track_velocity_file,
                                   ref_zero_doppler_time_spacing,
                                   ref_slant_range_spacing):
    """
    Write offsets covariance data from GDAL raster to HDF5 layer,
    and convert it to meters

    Parameters
    ----------
    infile: str
        File path to GDAL-friendly raster from where read data
    along_track_cov_ds: h5py.Dataset
        The variance of the along track dataset
    slant_range_cov_ds: h5py.Dataset
        The variane of the slant range dataset
    cross_cov_ds : h5py.Dataset
        The covariance between the along track and slant range dataset
    lines_per_block: int
        Lines per block to read in batch
    ground_track_velocity_file: str
        Ground track velocity file in radargrid generated by the get_geometry_product
    ref_zero_doppler_time_spacing : float
        Zero doppler time spacing of the reference RSLC
    ref_slant_range_spacing: float
        Slant range spacing of the reference RSLC
    """

    # Get shape of input file (same as output created from prep_insar)
    ds = gdal.Open(infile, gdal.GA_ReadOnly)
    length = ds.RasterYSize
    width = ds.RasterXSize

    # Open the ground track velocity file
    ground_track_velocity_ds = gdal.Open(ground_track_velocity_file,
                                         gdal.GA_ReadOnly)

    lines_per_block = min(length, lines_per_block)
    num_blocks = int(np.ceil(length / lines_per_block))

    # Iterate over available number of blocks
    for block in range(num_blocks):
        line_start = block * lines_per_block
        if block == num_blocks - 1:
            block_length = length - line_start
        else:
            block_length = lines_per_block

        # Read ground track velocity data block
        ground_track_velocity_data_block = \
            ground_track_velocity_ds.\
                GetRasterBand(1).ReadAsArray(0,
                                             line_start,
                                             width,
                                             block_length)

        # Read covariance data block along the track, the slant range,
        # and between along track and slant range
        along_track_cov_data_block, slant_range_cov_data_block,\
            cross_cov_data_block = [ds.GetRasterBand(band).\
                ReadAsArray(0, line_start, width, block_length)
                for band in [1, 2, 3]]

        output_slice = np.s_[line_start:line_start + block_length, :]
        # Convert the along track pixel offsets covariance to meters using the equation
        # along_track_offset_covaraince_in_meters =
        # along_track_offset_covaraince_in_pixels *
        # (ground_track_velocity * zero_doppler_spacing_of_RSLC)^2
        along_track_cov_data_block *= (ground_track_velocity_data_block \
            * ref_zero_doppler_time_spacing)**2
        along_track_cov_ds.write_direct(along_track_cov_data_block,
                                        dest_sel=output_slice)

        # Convert the slant range pixel offsets covariance to meters^2 using the equation
        # slant_range_offset_covaraince_in_meters =
        # slant_range_offset_covaraince_in_pixels *
        # slant_range_spacing^2
        slant_range_cov_data_block *= ref_slant_range_spacing**2
        slant_range_cov_ds.write_direct(slant_range_cov_data_block,
                                        dest_sel=output_slice)

        # Convert the cross covariance pixel offsets covariance to meters^2 using the equation
        # cross_offset_covaraince_in_meters =
        # cross_offset_covaraince_in_pixels *
        # slant_range_spacing * ground_track_velocity * zero_doppler_spacing_of_RSLC
        cross_cov_data_block *= ground_track_velocity_data_block \
            * ref_zero_doppler_time_spacing * ref_slant_range_spacing
        cross_cov_ds.write_direct(cross_cov_data_block,
                                  dest_sel=output_slice)

    # Add stats to the covaraince matrix
    for h5_ds in [along_track_cov_ds,
                  slant_range_cov_ds,
                  cross_cov_ds]:
        compute_stats_real_hdf5_dataset(h5_ds)


def write_data(infile, outfile, band, lines_per_block):
    '''
    Write data from GDAL raster to HDF5 layer
    Parameters
    ----------
    infile: str
        File path to GDAL-friendly raster from where read data
    outfile: h5py.File
        h5py Dataset where to write the data
    band: int
        Band of infile to read data from
    lines_per_block: int
        Lines per block to read in batch
    '''
    # Get shape of input file (same as output created from prepare_insar_hdf5)
    ds = gdal.Open(infile, gdal.GA_ReadOnly)
    length = ds.RasterYSize
    width = ds.RasterXSize

    lines_per_block = min(length, lines_per_block)
    num_blocks = int(np.ceil(length / lines_per_block))

    # Iterate over available number of blocks
    for block in range(num_blocks):
        line_start = block * lines_per_block
        if block == num_blocks - 1:
            block_length = length - line_start
        else:
            block_length = lines_per_block

        data_block = ds.GetRasterBand(band).ReadAsArray(0,
                                                        line_start,
                                                        width,
                                                        block_length)
        outfile.write_direct(data_block, dest_sel=
        np.s_[line_start:line_start + block_length, :])

    # Add statistics
    raster = isce3.io.Raster(infile)
    compute_stats_real_data(raster, outfile)


if __name__ == "__main__":
    '''Run offset product generation '''
    # Load command line args
    offsets_parser = YamlArgparse()
    args = offsets_parser.parse()

    # Get dictionary from CLI arguments
    offsets_runconfig = OffsetsProductRunConfig(args)

    # Prepare ROFF HDF5 product
    out_paths = prepare_insar_hdf5.run(offsets_runconfig.cfg)

    # Run offsets product generation
    run(offsets_runconfig.cfg, out_paths['ROFF'])
