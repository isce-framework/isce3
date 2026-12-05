#!/usr/bin/env python3

import journal
import pycuampcor
import pytest

from nisar.workflows.dense_offsets import get_ampcor_params
from nisar.workflows.helpers import (get_pixel_offsets_grid_shape,
                                     get_pixel_offsets_params)
from nisar.workflows.offsets_product import get_layer_params

SLC_SHAPE = (2000, 1500)


def make_cfg(windows, start=None, number=None, gross=(0, 0)):
    '''Minimal InSAR cfg with the offsets product of square layer windows'''
    offs = {'enabled': True, 'margin': 50, 'skip_range': 15,
            'skip_azimuth': 15, 'start_pixel_range': start,
            'start_pixel_azimuth': start, 'offset_width': number,
            'offset_length': number, 'gross_offset_range': gross[1],
            'gross_offset_azimuth': gross[0], 'gross_offset_filepath': None,
            'correlation_surface_oversampling_factor': 64}
    for i, win in enumerate(windows):
        offs[f'layer{i + 1}'] = {'window_range': win, 'window_azimuth': win,
                                 'half_search_range': 20 + 4 * i,
                                 'half_search_azimuth': 20 + 4 * i}
    return {'processing': {'offsets_product': offs}}


def create_layers(cfg):
    '''The CPU Ampcor objects of the layers of cfg, without images'''
    offs = cfg['processing']['offsets_product']
    keys = [key for key in offs if key.startswith('layer')]
    return pycuampcor.create_layers(
        [get_layer_params(offs[key], key) for key in keys], use_gpu=False,
        margin=offs['margin'], referenceImageHeight=SLC_SHAPE[0],
        referenceImageWidth=SLC_SHAPE[1], secondaryImageHeight=SLC_SHAPE[0],
        secondaryImageWidth=SLC_SHAPE[1], **get_ampcor_params(offs))


@pytest.mark.parametrize("windows", [(32, 64, 128), (64, 96, 196),
                                     (33, 64, 127)])
@pytest.mark.parametrize("start, number, gross", [
    (None, None, (0, 0)), (314, None, (0, 0)), (None, 90, (0, 0)),
    (None, None, (-60, 7))])
def test_layer_windows_on_product_grid(windows, start, number, gross):
    '''
    The layers' windows, created by pycuampcor, are centered on the grid of
    the offsets product (helpers), and have its shape
    '''
    cfg = make_cfg(windows, start, number, gross)
    shape = get_pixel_offsets_grid_shape(cfg, *SLC_SHAPE)
    _, _, rg_start, az_start, *_, rg_chip, az_chip, _ = \
        get_pixel_offsets_params(cfg)
    for ampcor, win in zip(create_layers(cfg), windows):
        assert (ampcor.numberWindowDown, ampcor.numberWindowAcross) == shape
        assert ampcor.referenceStartPixelAcrossStatic + win // 2 == \
            rg_start + rg_chip // 2
        assert ampcor.referenceStartPixelDownStatic + win // 2 == \
            az_start + az_chip // 2
    if number is not None:
        assert shape == (number, number)


def test_missing_window_size():
    '''A layer without its window size or search range is an error'''
    with pytest.raises(journal.ApplicationError):
        get_layer_params({'window_range': 64, 'window_azimuth': None,
                          'half_search_range': 20,
                          'half_search_azimuth': 20}, 'layer1')
