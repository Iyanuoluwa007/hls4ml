from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, Conv2D

import hls4ml

test_root_path = Path(__file__).parent

padds_options = ['same', 'valid']
chans_options = ['channels_last']
strides1d_options = [(1,), (2,)]
strides2d_options = [(1, 1), (2, 2)]


@pytest.mark.parametrize('chans', chans_options)
@pytest.mark.parametrize('padds', padds_options)
@pytest.mark.parametrize('strides', strides1d_options)
@pytest.mark.parametrize(
    'backend, io_type, strategy, rf',
    [
        ('Altera', 'io_parallel', 'resource', 1),
        ('Altera', 'io_stream', 'resource', 1),
        ('Vivado', 'io_parallel', 'resource', 1),
        ('Vitis', 'io_parallel', 'resource', 1),
        ('Vivado', 'io_parallel', 'latency', 1),
        ('Vitis', 'io_parallel', 'latency', 1),
        ('Vivado', 'io_parallel', 'latency', 14),
        ('Vitis', 'io_parallel', 'latency', 14),
        ('Vivado', 'io_stream', 'latency', 1),
        ('Vivado', 'io_stream', 'resource', 1),
        ('Vitis', 'io_stream', 'latency', 1),
        ('Vitis', 'io_stream', 'resource', 1),
        ('Catapult', 'io_stream', 'latency', 1),
        ('Catapult', 'io_stream', 'resource', 1),
        ('XLS', 'io_parallel', 'latency', 1),
    ],
)
def test_pointwiseconv1d(test_case_id, chans, padds, strides, backend, io_type, strategy, rf):
    model = tf.keras.models.Sequential()
    input_shape = (28, 3)
    filters = 32
    # XLS test is slow due to big IR size, we reduce dimensions to make it faster.
    if backend == 'XLS':
        input_shape = (14, 3)
        filters = 8

    model.add(
        Conv1D(
            filters=filters,
            kernel_size=(1,),
            strides=strides,
            padding=padds,
            input_shape=input_shape,
            kernel_initializer='normal',
            use_bias=False,
            data_format=chans,
            name='pointwise1d',
        )
    )
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(100, *input_shape)
    keras_prediction = model.predict(X_input)

    default_precision = 'fixed<32,16>'
    config = hls4ml.utils.config_from_keras_model(model, default_precision=default_precision, granularity='name')
    config['Model']['Strategy'] = strategy
    config['LayerName']['pointwise1d']['ReuseFactor'] = rf

    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)

    if backend != 'XLS' and not (backend == 'Altera' and io_type == 'io_stream'):
        assert 'Pointwise' in list(hls_model.graph.values())[1].class_name
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('chans', chans_options)
@pytest.mark.parametrize('padds', padds_options)
@pytest.mark.parametrize('strides', strides2d_options)
@pytest.mark.parametrize(
    'backend, io_type, strategy',
    [
        ('Altera', 'io_parallel', 'resource'),
        ('Altera', 'io_stream', 'resource'),
        ('Vivado', 'io_parallel', 'resource'),
        ('Vivado', 'io_parallel', 'latency'),
        ('Vivado', 'io_stream', 'latency'),
        ('Vivado', 'io_stream', 'resource'),
        ('Catapult', 'io_stream', 'latency'),
        ('Catapult', 'io_stream', 'resource'),
        ('XLS', 'io_parallel', 'latency'),
    ],
)
def test_pointwiseconv2d(test_case_id, chans, padds, strides, backend, io_type, strategy):
    model = tf.keras.models.Sequential()
    input_shape = (28, 28, 3)
    filters = 32

    # XLS test is slow due to big IR size, we reduce dimensions to make it faster.
    if backend == 'XLS':
        input_shape = (14, 14, 3)
        filters = 8

    model.add(
        Conv2D(
            filters=filters,
            kernel_size=(1, 1),
            strides=strides,
            padding=padds,
            input_shape=input_shape,
            kernel_initializer='normal',
            use_bias=False,
            data_format=chans,
            name='pointwise2d',
        )
    )

    model.compile(optimizer='adam', loss='mse')
    X_input = np.random.rand(100, *input_shape)
    keras_prediction = model.predict(X_input)

    default_precision = 'fixed<32, 9>'

    config = hls4ml.utils.config_from_keras_model(model, default_precision=default_precision)
    config['Model']['Strategy'] = strategy
    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)

    if backend != 'XLS' and not (backend == 'Altera' and io_type == 'io_stream'):
        assert 'Pointwise' in list(hls_model.graph.values())[1].class_name
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
def test_pointwise_config(test_case_id, strategy):
    model = tf.keras.models.Sequential()
    input_shape = (8, 8, 3)
    model.add(
        Conv2D(
            filters=8,
            kernel_size=(1, 1),
            input_shape=input_shape,
            kernel_initializer='normal',
            use_bias=False,
            name='conv2d_1x1',
        )
    )

    model.compile(optimizer='adam', loss='mse')

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['Model']['Strategy'] = strategy
    config['LayerName']['conv2d_1x1']['Strategy'] = strategy  # Will fail if the strategy is not lowercase
    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir)
    # Model will fail to compile if strategy was set incorrectly
    hls_model.compile()


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('layer_type', ['Dense', 'Conv1D', 'Conv2D'])
@pytest.mark.parametrize('reuse_factor', [3, 5, 24])
def test_pointwise_invalid_reuse_factor(test_case_id, backend, io_type, layer_type, reuse_factor):
    """The layer keeps the closest valid reuse factor when it is replaced with a pointwise convolution."""
    shape = (3, 3, 4) if layer_type == 'Conv2D' else (5, 4)
    layer = {
        'Dense': lambda: tf.keras.layers.Dense(6, name='layer'),
        'Conv1D': lambda: tf.keras.layers.Conv1D(6, 1, name='layer'),
        'Conv2D': lambda: tf.keras.layers.Conv2D(6, 1, name='layer'),
    }[layer_type]()
    model = tf.keras.models.Sequential([tf.keras.layers.Input(shape), layer])
    X_input = (np.random.default_rng(0).integers(-64, 64, (10, *shape)) / 64).astype(np.float32)

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='fixed<32,12>'
    )
    config['LayerName']['layer']['Strategy'] = 'Resource'
    config['LayerName']['layer']['ReuseFactor'] = reuse_factor
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend, io_type=io_type
    )

    node = hls_model.graph['layer']
    assert node.class_name.startswith('PointwiseConv')
    assert node.get_attr('reuse_factor') in hls_model.config.backend.get_valid_reuse_factors(4, 6)

    hls_model.compile()
    keras_prediction = model.predict(X_input)
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)
