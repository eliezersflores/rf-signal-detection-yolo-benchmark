'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Registry of the detectors compared in this work.

The benchmark is organized along two axes, which are kept separate on purpose
so that each one answers a single question.

The MODEL-SIZE axis spans the five YOLOv26 variants, from nano to extra large,
and answers how much detection performance is actually bought by model capacity
on this task. The preliminary version of this study evaluated only the medium
variant, so the return on each increment of capacity was not known.

The ARCHITECTURAL-GENERATION axis compares the medium variant of four YOLO
generations, all at the same model size, and answers how much of the
performance comes from the architecture generation rather than from capacity.
Holding the model size fixed is what makes this comparison interpretable.
'''

# Each entry maps a registry key to the Ultralytics checkpoint name and the
# axis it belongs to. 'label' is the name used in the paper.

MODELS = {
    'yolo26n': {
        'checkpoint': 'yolo26n.pt',
        'axis': 'size',
        'label': 'YOLOv26n',
        'scale': 'nano',
        'generation': 'v26',
    },
    'yolo26s': {
        'checkpoint': 'yolo26s.pt',
        'axis': 'size',
        'label': 'YOLOv26s',
        'scale': 'small',
        'generation': 'v26',
    },
    'yolo26m': {
        'checkpoint': 'yolo26m.pt',
        'axis': 'both',
        'label': 'YOLOv26m',
        'scale': 'medium',
        'generation': 'v26',
    },
    'yolo26l': {
        'checkpoint': 'yolo26l.pt',
        'axis': 'size',
        'label': 'YOLOv26l',
        'scale': 'large',
        'generation': 'v26',
    },
    'yolo26x': {
        'checkpoint': 'yolo26x.pt',
        'axis': 'size',
        'label': 'YOLOv26x',
        'scale': 'extra large',
        'generation': 'v26',
    },
    'yolo12m': {
        'checkpoint': 'yolo12m.pt',
        'axis': 'generation',
        'label': 'YOLOv12m',
        'scale': 'medium',
        'generation': 'v12',
    },
    'yolo11m': {
        'checkpoint': 'yolo11m.pt',
        'axis': 'generation',
        'label': 'YOLOv11m',
        'scale': 'medium',
        'generation': 'v11',
    },
    'yolov8m': {
        'checkpoint': 'yolov8m.pt',
        'axis': 'generation',
        'label': 'YOLOv8m',
        'scale': 'medium',
        'generation': 'v8',
    },
}

# Order used in every table and figure. The model-size axis is listed first,
# in increasing capacity, then the earlier generations in decreasing recency.
MODEL_ORDER = [
    'yolo26n',
    'yolo26s',
    'yolo26m',
    'yolo26l',
    'yolo26x',
    'yolo12m',
    'yolo11m',
    'yolov8m',
]

SCALE_AXIS = ['yolo26n', 'yolo26s', 'yolo26m', 'yolo26l', 'yolo26x']
GENERATION_AXIS = ['yolo26m', 'yolo12m', 'yolo11m', 'yolov8m']


def checkpoint_of(name):
    if name not in MODELS:
        raise ValueError(
            f'Unknown model {name!r}. Available: {", ".join(MODEL_ORDER)}'
        )
    return MODELS[name]['checkpoint']


# INFERENCE MODES OF YOLOv26
#
# YOLOv26 is trained with two heads on the same features: a one-to-one head,
# whose predictions need no non-maximum suppression and which the framework
# uses by default, and a one-to-many head, whose overlapping candidates are
# pruned by non-maximum suppression as in the earlier generations. Both heads
# are part of every trained checkpoint, and the framework selects the second
# with end2end=False, without retraining. Each YOLOv26 model is therefore
# evaluated in both modes. A configuration is a model key, optionally followed
# by NMS_SUFFIX for the one-to-many mode; the same weights serve both.

NMS_SUFFIX = '_nms'
DUAL_HEAD = list(SCALE_AXIS)

CONFIG_ORDER = (
    list(SCALE_AXIS)
    + [m + NMS_SUFFIX for m in DUAL_HEAD]
    + [m for m in MODEL_ORDER if m not in SCALE_AXIS]
)


def model_of(config):
    '''Model key whose weights a configuration uses.'''
    return config[:-len(NMS_SUFFIX)] if config.endswith(NMS_SUFFIX) else config


def is_nms_mode(config):
    return config.endswith(NMS_SUFFIX)


def end2end_of(config):
    '''Value of the framework's end2end argument for a configuration.

    None leaves the framework default, which is the one-to-one head for
    YOLOv26 and non-maximum suppression for the earlier generations.
    '''
    return False if is_nms_mode(config) else None


def config_label(config):
    label = MODELS[model_of(config)]['label']
    return label + ' (NMS)' if is_nms_mode(config) else label
