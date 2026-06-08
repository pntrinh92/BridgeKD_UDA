# Obtained from: https://github.com/open-mmlab/mmsegmentation/tree/v0.16.0
# Modifications: Support UDA models

import warnings

from copy import deepcopy
from mmcv.cnn import MODELS as MMCV_MODELS
from mmcv.cnn.bricks.registry import ATTENTION as MMCV_ATTENTION
from mmcv.utils import Registry

MODELS = Registry('models', parent=MMCV_MODELS)
ATTENTION = Registry('attention', parent=MMCV_ATTENTION)

BACKBONES = MODELS
NECKS = MODELS
HEADS = MODELS
LOSSES = MODELS
SEGMENTORS = MODELS
UDA = MODELS


def build_backbone(cfg):
    """Build backbone."""
    return BACKBONES.build(cfg)


def build_neck(cfg):
    """Build neck."""
    return NECKS.build(cfg)


def build_head(cfg):
    """Build head."""
    return HEADS.build(cfg)


def build_loss(cfg):
    """Build loss."""
    return LOSSES.build(cfg)


def build_train_model(cfg, train_cfg=None, test_cfg=None):
    """Build model."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn(
            'train_cfg and test_cfg is deprecated, '
            'please specify them in model', UserWarning)
    assert cfg.model.get('train_cfg') is None or train_cfg is None, \
        'train_cfg specified in both outer field and model field '
    assert cfg.model.get('test_cfg') is None or test_cfg is None, \
        'test_cfg specified in both outer field and model field '
    if 'uda' in cfg:
        cfg.uda['model'] = cfg.model
        cfg.uda['max_iters'] = cfg.runner.max_iters

        if 'kd_model' in cfg.uda.keys():
            if 'two_step' in cfg.uda.keys():
                # if this is two_step, our student is mit_b1; teacher is pre-adapted mit_b5
                if (cfg.uda['ema_model'] == 'mit_b5') and ('mit' in cfg.uda['kd_model']):
                    cfg.uda['ema_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['ema_model']['pretrained'] = 'pretrained/mit_b5.pth'
                    cfg.uda['ema_model']['backbone']['type'] = 'mit_b5'
                    cfg.uda['ema_model']['decode_head']['in_channels'] = [64,128,320,512]

                # if this is two_step, our student is dlv2; teacher is pre-adapted mit_b5
                if (cfg.uda['ema_model'] == 'mit_b5') and (cfg.uda['kd_model'] == 'dlv2'):
                    # Currently, cfg.uda['model'] is based on DeepLab-V2
                    # We need to change this cfg to MiT-B5 model for ema_model (Teacher)
                    cfg.uda['ema_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['ema_model']['pretrained'] = 'pretrained/mit_b5.pth'
                    cfg.uda['ema_model']['backbone'] = dict(type='mit_b5', style='pytorch', pretrained=None) # do not forget to include pretrained=None (otherwise raises error in encoder_decoder.py line 43)
                    cfg.uda['ema_model']['decode_head'] = dict(
                        type='HRDAHead',
                        in_channels=[64,128,320,512],
                        in_index=[0,1,2,3],
                        channels=256,
                        dropout_ratio=0.1,
                        num_classes=19,
                        norm_cfg=dict(type='BN', requires_grad=True),
                        align_corners=False,
                        decoder_params=dict(
                            embed_dims=256,
                            embed_cfg=dict(type='mlp', act_cfg=None, norm_cfg=None),
                            embed_neck_cfg=dict(type='mlp', act_cfg=None, norm_cfg=None),
                            fusion_cfg=dict(type='aspp', 
                                            sep=True, 
                                            dilations=(1, 6, 12, 18), 
                                            pool=False,
                                            act_cfg=dict(type='ReLU'), 
                                            norm_cfg=dict(type='BN', requires_grad=True))), 
                        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                        single_scale_head='DAFormerHead',
                        attention_classwise=True, 
                        hr_loss_weight=0.1
                    )
                    
            else:
                # teacher and large student are mit_b5, but kd_model (i.e., small student) is mit_b1
                if cfg.uda['kd_model'] == 'mit_b0':
                    cfg.uda['kd_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['kd_model']['pretrained'] = 'pretrained/mit_b0.pth'
                    cfg.uda['kd_model']['backbone']['type'] = 'mit_b0'
                    cfg.uda['kd_model']['decode_head']['in_channels'] = [32,64,160,256]

                elif cfg.uda['kd_model'] == 'mit_b1':
                    cfg.uda['kd_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['kd_model']['pretrained'] = 'pretrained/mit_b1.pth'
                    cfg.uda['kd_model']['backbone']['type'] = 'mit_b1'
                    cfg.uda['kd_model']['decode_head']['in_channels'] = [64,128,320,512]

                elif cfg.uda['kd_model'] == 'mit_b2':
                    cfg.uda['kd_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['kd_model']['pretrained'] = 'pretrained/mit_b2.pth'
                    cfg.uda['kd_model']['backbone']['type'] = 'mit_b2'
                    cfg.uda['kd_model']['decode_head']['in_channels'] = [64,128,320,512]

                elif cfg.uda['kd_model'] == 'mit_b4':
                    cfg.uda['kd_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['kd_model']['pretrained'] = 'pretrained/mit_b4.pth'
                    cfg.uda['kd_model']['backbone']['type'] = 'mit_b4'
                    cfg.uda['kd_model']['decode_head']['in_channels'] = [64,128,320,512]

                elif cfg.uda['kd_model'] == "dlv2":
                    # Currently, cfg.uda['model'] is based on MiT-B5
                    # We need to change this cfg to DeepLab-V2 model for kd_model (Small Student)
                    cfg.uda['kd_model'] = deepcopy(cfg.uda['model'])
                    cfg.uda['kd_model']['pretrained'] = 'open-mmlab://resnet101_v1c'
                    cfg.uda['kd_model']['backbone'] = dict(
                        type='ResNetV1c',
                        depth=101,
                        num_stages=4,
                        out_indices=(0,1,2,3),
                        dilations=(1,1,2,4),
                        strides=(1,2,1,1),
                        norm_cfg=dict(type='BN', requires_grad=True),
                        norm_eval=False,
                        style='pytorch',
                        contract_dilation=True,
                        pretrained=None
                    ) 
                    cfg.uda['kd_model']['decode_head'] = dict(
                        type='HRDAHead',
                        in_channels=2048,
                        in_index=3,
                        dilations=(6,12),
                        num_classes=19, 
                        align_corners=False,
                        init_cfg=dict(type='Normal', std=0.01, override=dict(name='aspp_modules')),
                        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                        single_scale_head='DLV2Head',
                        attention_classwise=True,
                        hr_loss_weight=0.1
                    )

        return UDA.build(
            cfg.uda, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))
    else:
        return SEGMENTORS.build(
            cfg.model,
            default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))


def build_segmentor(cfg, train_cfg=None, test_cfg=None):
    """Build segmentor."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn(
            'train_cfg and test_cfg is deprecated, '
            'please specify them in model', UserWarning)
    assert cfg.get('train_cfg') is None or train_cfg is None, \
        'train_cfg specified in both outer field and model field '
    assert cfg.get('test_cfg') is None or test_cfg is None, \
        'test_cfg specified in both outer field and model field '
    return SEGMENTORS.build(
        cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))
