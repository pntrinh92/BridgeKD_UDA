# Obtained from: https://github.com/lhoyer/DAFormer
# Modifications:
# - Delete tensors after usage to free GPU memory
# - Add HRDA debug visualizations
# - Support ImageNet feature distance for LR and HR predictions of HRDA
# - Add masked image consistency
# - Update debug image system
# ---------------------------------------------------------------
# We mainly modify the forward_train function from the original code in DAFormer/MIC.
#
# Most of the lines are based on:
# Copyright (c) 2021-2022 ETH Zurich, Lukas Hoyer. All rights reserved.
# Licensed under the Apache License, Version 2.0
# ---------------------------------------------------------------

# The ema model update and the domain-mixing are based on:
# https://github.com/vikolss/DACS
# Copyright (c) 2020 vikolss. Licensed under the MIT License.
# A copy of the license is available at resources/license_dacs

import math
import os
import random
from copy import deepcopy

import mmcv
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.nn import functional as F
from torch.nn.modules.dropout import _DropoutNd

from mmseg.core import add_prefix
from mmseg.models import UDA, HRDAEncoderDecoder, build_segmentor
from mmseg.models.segmentors.hrda_encoder_decoder import crop
from mmseg.models.uda.masking_consistency_module import \
    MaskingConsistencyModule
from mmseg.models.uda.uda_decorator import UDADecorator, get_module
from mmseg.models.utils.dacs_transforms import (denorm, get_class_masks,
                                                get_mean_std, strong_transform)
from mmseg.models.utils.timm_compat import DropPath
from mmseg.models.utils.visualization import prepare_debug_out, subplotimg
from mmseg.utils.utils import downscale_label_ratio
from mmcv.runner import load_checkpoint

def _params_equal(ema_model, model):
    for ema_param, param in zip(ema_model.named_parameters(),
                                model.named_parameters()):
        if not torch.equal(ema_param[1].data, param[1].data):
            # print("Difference in", ema_param[0])
            return False
    return True


def calc_grad_magnitude(grads, norm_type=2.0):
    norm_type = float(norm_type)
    if norm_type == math.inf:
        norm = max(p.abs().max() for p in grads)
    else:
        norm = torch.norm(
            torch.stack([torch.norm(p, norm_type) for p in grads]), norm_type)

    return norm


def object_wise_inconsistency(logits_teacher, logits_student, labels=None):
    # logits should be (batch=2, class=19, height=1024, width=1024)
    if labels != None:
        ignore = labels != 255 # False for label=255, dim=(2,1,1024,1024)

    teacher_pred_indices = torch.max(logits_teacher, dim=1)[1] # (2,1024,1024)
    if labels != None:
        one_hot_teacher = ignore * torch.nn.functional.one_hot(teacher_pred_indices, num_classes=19).permute(0,3,1,2) # (2,19,1024,1024)
    else:
        one_hot_teacher = torch.nn.functional.one_hot(teacher_pred_indices, num_classes=19).permute(0,3,1,2) # (2,19,1024,1024)
    one_hot_teacher = one_hot_teacher == 1 # (2,19,1024,1024) make it boolean, True for 1 and False for 0

    student_pred_indices = torch.max(logits_student, dim=1)[1] # (2,1024,1024)
    if labels != None:
        one_hot_student = ignore * torch.nn.functional.one_hot(student_pred_indices, num_classes=19).permute(0,3,1,2)
    else:
        one_hot_student = torch.nn.functional.one_hot(student_pred_indices, num_classes=19).permute(0,3,1,2)
    ont_hot_student = one_hot_student == 1 # (2,19,1024,1024) make it boolean, True for 1 and False for 0 

    intersection = torch.logical_and(one_hot_teacher, one_hot_student) # (2,19,1024,1024)
    intersection = intersection.permute(0,2,3,1).reshape(2,-1,19)
    intersection = torch.sum(intersection, dim=1) # (2,19)

    union = torch.logical_or(one_hot_teacher, one_hot_student) # (2,19,1024,1024)
    union = union.permute(0,2,3,1).reshape(2,-1,19)
    union = torch.sum(union, dim=1) # (2,19)
    noise_mask = union > int(1024*1024*1e-3) # ignore inconsistency if union is less than 0.1% of img

    inconsistency = 1 - (intersection / (union + 1e-9)) # (2,19)
    inconsistency = (noise_mask * inconsistency).sum(0)
    object_num = noise_mask.sum(0)

    inconsistency_dict={}
    for i in range(19):
        inconsistency_dict[str(i)] = float(inconsistency[i].cpu())

    object_num_dict={}
    for i in range(19):
        object_num_dict[str(i)] = int(object_num[i].cpu())

    return inconsistency_dict, object_num_dict

@UDA.register_module()
class DACS(UDADecorator):

    def __init__(self, **cfg):
        super(DACS, self).__init__(**cfg)
        self.local_iter = 0
        self.max_iters = cfg['max_iters']
        self.source_only = cfg['source_only']
        self.alpha = cfg['alpha']
        self.pseudo_threshold = cfg['pseudo_threshold']
        self.psweight_ignore_top = cfg['pseudo_weight_ignore_top']
        self.psweight_ignore_bottom = cfg['pseudo_weight_ignore_bottom']
        self.fdist_lambda = cfg['imnet_feature_dist_lambda']
        self.fdist_classes = cfg['imnet_feature_dist_classes']
        self.fdist_scale_min_ratio = cfg['imnet_feature_dist_scale_min_ratio']
        self.enable_fdist = self.fdist_lambda > 0
        self.mix = cfg['mix']
        self.blur = cfg['blur']
        self.color_jitter_s = cfg['color_jitter_strength']
        self.color_jitter_p = cfg['color_jitter_probability']
        self.mask_mode = cfg['mask_mode']
        self.enable_masking = self.mask_mode is not None
        self.print_grad_magnitude = cfg['print_grad_magnitude']
        assert self.mix == 'class'

        self.debug_fdist_mask = None
        self.debug_gt_rescale = None

        self.class_probs = {}
        ema_cfg = deepcopy(cfg['model'])

        if not self.source_only:
            if self.two_step_kd == True:
                self.ema_model = build_segmentor(deepcopy(cfg['ema_model']))
            else:
                self.ema_model = build_segmentor(ema_cfg)

        self.mic = None
        if self.enable_masking:
            self.mic = MaskingConsistencyModule(require_teacher=False, cfg=cfg)

        if self.enable_fdist:
            if self.two_step_kd == True:
                if 'mit' in self.kd_backbone:
                    self.imnet_model = build_segmentor(deepcopy(cfg['ema_model'])) # large models
                elif 'ResNet' in self.kd_backbone:
                    # For DeepLab-V2, we cannot use MiT backbone as imnet_model 
                    # because output logits' dimension of DeepLab and MiT are different
                    self.imnet_model = build_segmentor(deepcopy(cfg['model'])) # DeepLab-V2
            else:
                self.imnet_model = build_segmentor(deepcopy(cfg['model']))
                self.kd_imnet_model = None
                if self.kd and self.kd_backbone is not None and \
                        'ResNet' in self.kd_backbone:
                    self.kd_imnet_model = build_segmentor(
                        deepcopy(cfg['kd_model']))
        else:
            self.imnet_model = None
            self.kd_imnet_model = None


    def get_ema_model(self):
        return get_module(self.ema_model)

    def get_imnet_model(self):
        return get_module(self.imnet_model)

    def get_kd_imnet_model(self):
        return get_module(self.kd_imnet_model)

    def get_kd_model(self):
        return get_module(self.kd_model)

    def _load_pretrained_ema_weights(self):
        # For two-stage, we should load pre-trained large models (either teacher or student)
        # load pretrained teacher
        checkpoint = load_checkpoint(
            self.get_ema_model(),
            self.pretrained_ema,
            map_location=self.device,
            revise_keys=[(r'^module\.', ''), ('model.', '')])
        # In revise_keys, 'model' is student during pre-training
        # to load teacher during pre-training, change 'model' to 'ema_model'
        for param in self.get_ema_model().parameters():
            param.detach_()

        # load pretrained small student
        if self.pretrained_kd != None:
            checkpoint = load_checkpoint(
                self.get_model(),
                self.pretrained_kd,
                map_location=self.device,
                revise_keys=[(r'^module\.', ''), ('kd_model.', '')]) 
            # In revise_keys, 'kd_model' is small student during pre-training in one-stage        


    def _init_ema_weights(self):
        if self.source_only:
            return
        for param in self.get_ema_model().parameters():
            param.detach_()
        mp = list(self.get_model().parameters())
        mcp = list(self.get_ema_model().parameters())
        for i in range(0, len(mp)):
            if not mcp[i].data.shape:  # scalar tensor
                mcp[i].data = mp[i].data.clone()
            else:
                mcp[i].data[:] = mp[i].data[:].clone()

    def _update_ema(self, iter):
        if self.source_only:
            return
        alpha_teacher = min(1 - 1 / (iter + 1), self.alpha)
        for ema_param, param in zip(self.get_ema_model().parameters(),
                                    self.get_model().parameters()):
            if not param.data.shape:  # scalar tensor
                ema_param.data = \
                    alpha_teacher * ema_param.data + \
                    (1 - alpha_teacher) * param.data
            else:
                ema_param.data[:] = \
                    alpha_teacher * ema_param[:].data[:] + \
                    (1 - alpha_teacher) * param[:].data[:]

    def train_step(self, data_batch, optimizer, **kwargs):
        """The iteration step during training.

        This method defines an iteration step during training, except for the
        back propagation and optimizer updating, which are done in an optimizer
        hook. Note that in some complicated cases or models, the whole process
        including back propagation and optimizer updating is also defined in
        this method, such as GAN.

        Args:
            data (dict): The output of dataloader.
            optimizer (:obj:`torch.optim.Optimizer` | dict): The optimizer of
                runner is passed to ``train_step()``. This argument is unused
                and reserved.

        Returns:
            dict: It should contain at least 3 keys: ``loss``, ``log_vars``,
                ``num_samples``.
                ``loss`` is a tensor for back propagation, which can be a
                weighted sum of multiple losses.
                ``log_vars`` contains all the variables to be sent to the
                logger.
                ``num_samples`` indicates the batch size (when the model is
                DDP, it means the batch size on each GPU), which is used for
                averaging the logs.
        """

        optimizer.zero_grad()
        log_vars = self(**data_batch)
        optimizer.step()

        log_vars.pop('loss', None)  # remove the unnecessary 'loss'
        outputs = dict(
            log_vars=log_vars, num_samples=len(data_batch['img_metas']))
        return outputs

    def masked_feat_dist(self, f1, f2, mask=None):
        feat_diff = f1 - f2
        # mmcv.print_log(f'fdiff: {feat_diff.shape}', 'mmseg')
        pw_feat_dist = torch.norm(feat_diff, dim=1, p=2)
        # mmcv.print_log(f'pw_fdist: {pw_feat_dist.shape}', 'mmseg')
        if mask is not None:
            # mmcv.print_log(f'fd mask: {mask.shape}', 'mmseg')
            pw_feat_dist = pw_feat_dist[mask.squeeze(1)]
            # mmcv.print_log(f'fd masked: {pw_feat_dist.shape}', 'mmseg')
        # If the mask is empty, the mean will be NaN. However, as there is
        # no connection in the compute graph to the network weights, the
        # network gradients are zero and no weight update will happen.
        # This can be verified with print_grad_magnitude.
        return torch.mean(pw_feat_dist)

    def calc_feat_dist(self, img, gt, feat=None):
        assert self.enable_fdist
        # Features from multiple input scales (see HRDAEncoderDecoder)
        if isinstance(self.get_model(), HRDAEncoderDecoder) and \
                self.get_model().feature_scale in \
                self.get_model().feature_scale_all_strs:
            lay = -1
            feat = [f[lay] for f in feat]
            with torch.no_grad():
                self.get_imnet_model().eval()
                feat_imnet = self.get_imnet_model().extract_feat(img)
                feat_imnet = [f[lay].detach() for f in feat_imnet]
            feat_dist = 0
            n_feat_nonzero = 0
            for s in range(len(feat_imnet)):
                if self.fdist_classes is not None:
                    fdclasses = torch.tensor(
                        self.fdist_classes, device=gt.device)
                    gt_rescaled = gt.clone()
                    if s in HRDAEncoderDecoder.last_train_crop_box:
                        gt_rescaled = crop(
                            gt_rescaled,
                            HRDAEncoderDecoder.last_train_crop_box[s])
                    scale_factor = gt_rescaled.shape[-1] // feat[s].shape[-1]
                    gt_rescaled = downscale_label_ratio(
                        gt_rescaled, scale_factor, self.fdist_scale_min_ratio,
                        self.num_classes, 255).long().detach()
                    fdist_mask = torch.any(gt_rescaled[..., None] == fdclasses,
                                           -1)
                    fd_s = self.masked_feat_dist(feat[s], feat_imnet[s],
                                                 fdist_mask)
                    feat_dist += fd_s
                    if fd_s != 0:
                        n_feat_nonzero += 1
                    del fd_s
                    if s == 0:
                        self.debug_fdist_mask = fdist_mask
                        self.debug_gt_rescale = gt_rescaled
                else:
                    raise NotImplementedError
        else:
            with torch.no_grad():
                self.get_imnet_model().eval()
                feat_imnet = self.get_imnet_model().extract_feat(img)
                feat_imnet = [f.detach() for f in feat_imnet]
            lay = -1
            if self.fdist_classes is not None:
                fdclasses = torch.tensor(self.fdist_classes, device=gt.device)
                scale_factor = gt.shape[-1] // feat[lay].shape[-1]
                gt_rescaled = downscale_label_ratio(gt, scale_factor,
                                                    self.fdist_scale_min_ratio,
                                                    self.num_classes,
                                                    255).long().detach()
                fdist_mask = torch.any(gt_rescaled[..., None] == fdclasses, -1)
                feat_dist = self.masked_feat_dist(feat[lay], feat_imnet[lay],
                                                  fdist_mask)
                self.debug_fdist_mask = fdist_mask
                self.debug_gt_rescale = gt_rescaled
            else:
                feat_dist = self.masked_feat_dist(feat[lay], feat_imnet[lay])
        feat_dist = self.fdist_lambda * feat_dist
        feat_loss, feat_log = self._parse_losses(
            {'loss_imnet_feat_dist': feat_dist})
        feat_log.pop('loss', None)
        return feat_loss, feat_log

    def calc_kd_feat_dist(self, img, gt, feat=None):
        assert self.enable_fdist
        # Features from multiple input scales (see HRDAEncoderDecoder)
        if isinstance(self.get_kd_model(), HRDAEncoderDecoder) and \
                self.get_kd_model().feature_scale in \
                self.get_kd_model().feature_scale_all_strs:
            lay = -1
            feat = [f[lay] for f in feat]
            with torch.no_grad():
                self.get_kd_imnet_model().eval()
                feat_imnet = self.get_kd_imnet_model().extract_feat(img)
                feat_imnet = [f[lay].detach() for f in feat_imnet]
            feat_dist = 0
            n_feat_nonzero = 0
            for s in range(len(feat_imnet)):
                if self.fdist_classes is not None:
                    fdclasses = torch.tensor(
                        self.fdist_classes, device=gt.device)
                    gt_rescaled = gt.clone()
                    if s in HRDAEncoderDecoder.last_train_crop_box:
                        gt_rescaled = crop(
                            gt_rescaled,
                            HRDAEncoderDecoder.last_train_crop_box[s])
                    scale_factor = gt_rescaled.shape[-1] // feat[s].shape[-1]
                    gt_rescaled = downscale_label_ratio(
                        gt_rescaled, scale_factor, self.fdist_scale_min_ratio,
                        self.num_classes, 255).long().detach()
                    fdist_mask = torch.any(gt_rescaled[..., None] == fdclasses,
                                           -1)
                    fd_s = self.masked_feat_dist(feat[s], feat_imnet[s],
                                                 fdist_mask)
                    feat_dist += fd_s
                    if fd_s != 0:
                        n_feat_nonzero += 1
                    del fd_s
                    if s == 0:
                        self.debug_fdist_mask = fdist_mask
                        self.debug_gt_rescale = gt_rescaled
                else:
                    raise NotImplementedError
        else:
            with torch.no_grad():
                self.get_kd_imnet_model().eval()
                feat_imnet = self.get_kd_imnet_model().extract_feat(img)
                feat_imnet = [f.detach() for f in feat_imnet]
            lay = -1
            if self.fdist_classes is not None:
                fdclasses = torch.tensor(self.fdist_classes, device=gt.device)
                scale_factor = gt.shape[-1] // feat[lay].shape[-1]
                gt_rescaled = downscale_label_ratio(gt, scale_factor,
                                                    self.fdist_scale_min_ratio,
                                                    self.num_classes,
                                                    255).long().detach()
                fdist_mask = torch.any(gt_rescaled[..., None] == fdclasses, -1)
                feat_dist = self.masked_feat_dist(feat[lay], feat_imnet[lay],
                                                  fdist_mask)
                self.debug_fdist_mask = fdist_mask
                self.debug_gt_rescale = gt_rescaled
            else:
                feat_dist = self.masked_feat_dist(feat[lay], feat_imnet[lay])
        feat_dist = self.fdist_lambda * feat_dist
        feat_loss, feat_log = self._parse_losses(
            {'loss_imnet_feat_dist': feat_dist})
        feat_log.pop('loss', None)
        return feat_loss, feat_log

    def update_debug_state(self):
        debug = self.local_iter % self.debug_img_interval == 0
        self.get_model().automatic_debug = False
        self.get_model().debug = debug
        if not self.source_only:
            self.get_ema_model().automatic_debug = False
            self.get_ema_model().debug = debug
        if self.mic is not None:
            self.mic.debug = debug

    def get_pseudo_label_and_weight(self, logits):
        ema_softmax = torch.softmax(logits.detach(), dim=1)
        pseudo_prob, pseudo_label = torch.max(ema_softmax, dim=1)
        ps_large_p = pseudo_prob.ge(self.pseudo_threshold).long() == 1
        ps_size = pseudo_label.numel()
        pseudo_weight = torch.sum(ps_large_p).item() / ps_size
        pseudo_weight = pseudo_weight * torch.ones(
            pseudo_prob.shape, device=logits.device)
        return pseudo_label, pseudo_weight

    def filter_valid_pseudo_region(self, pseudo_weight, valid_pseudo_mask):
        if self.psweight_ignore_top > 0:
            # Don't trust pseudo-labels in regions with potential
            # rectification artifacts. This can lead to a pseudo-label
            # drift from sky towards building or traffic light.
            assert valid_pseudo_mask is None
            pseudo_weight[:, :self.psweight_ignore_top, :] = 0
        if self.psweight_ignore_bottom > 0:
            assert valid_pseudo_mask is None
            pseudo_weight[:, -self.psweight_ignore_bottom:, :] = 0
        if valid_pseudo_mask is not None:
            pseudo_weight *= valid_pseudo_mask.squeeze(1)
        return pseudo_weight

    def forward_train(self,
                      img,
                      img_metas,
                      gt_semantic_seg,
                      target_img,
                      target_img_metas,
                      rare_class=None,
                      valid_pseudo_mask=None):
        """Forward function for training.

        Args:
            img (Tensor): Input images.
            img_metas (list[dict]): List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:Collect`.
            gt_semantic_seg (Tensor): Semantic segmentation masks
                used if the architecture supports semantic segmentation task.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        log_vars = {}
        batch_size = img.shape[0]
        dev = img.device
        self.device = dev

        # Init/update ema model
        if (self.local_iter == 0) and (self.two_step_kd == False):
            self._init_ema_weights()
            # assert _params_equal(self.get_ema_model(), self.get_model())

        if (self.local_iter > 0) and (self.two_step_kd == False):
            self._update_ema(self.local_iter)
            # assert not _params_equal(self.get_ema_model(), self.get_model())
            # assert self.get_ema_model().training

        if (self.local_iter == 0) and (self.two_step_kd == True):
            # In two_step_kd, we assume that ema_model (i.e., mit_b5) is already adapted
            #                 so, no need to update its parameters
            self._load_pretrained_ema_weights()

        if self.mic is not None:
            self.mic.update_weights(self.get_model(), self.local_iter)

        self.update_debug_state()
        seg_debug = {}

        means, stds = get_mean_std(img_metas, dev)
        strong_parameters = {
            'mix': None,
            'color_jitter': random.uniform(0, 1),
            'color_jitter_s': self.color_jitter_s,
            'color_jitter_p': self.color_jitter_p,
            'blur': random.uniform(0, 1) if self.blur else 0,
            'mean': means[0].unsqueeze(0),  # assume same normalization
            'std': stds[0].unsqueeze(0)
        }

        # Train on source images
        clean_losses, clean_seg_logits, clean_seg_logits_resize = self.get_model().forward_train(
            img, img_metas, gt_semantic_seg, return_feat=True)
        src_feat = clean_losses.pop('features')
        seg_debug['Source'] = self.get_model().debug_output
        clean_loss, clean_log_vars = self._parse_losses(clean_losses)
        log_vars.update(clean_log_vars)
        clean_loss.backward(retain_graph=self.enable_fdist)
        if self.print_grad_magnitude:
            params = self.get_model().backbone.parameters()
            seg_grads = [
                p.grad.detach().clone() for p in params if p.grad is not None
            ]
            grad_mag = calc_grad_magnitude(seg_grads)
            mmcv.print_log(f'Seg. Grad.: {grad_mag}', 'mmseg')

        # Train on source images (KD student model)
        if (self.kd == True) and (self.two_step_kd == False):
            # segmentation error on source images
            kd_clean_losses, kd_src_seg_logits, kd_src_seg_logits_resize = self.get_kd_model().forward_train(
                                img, img_metas, gt_semantic_seg, return_feat=True)
            kd_src_feat = kd_clean_losses.pop('features')
            kd_clean_losses = add_prefix(kd_clean_losses, 'kd')
            kd_clean_loss, kd_clean_log_vars = self._parse_losses(kd_clean_losses)
            log_vars.update(kd_clean_log_vars)
            if self.kd_backbone != 'mit_b0':
                kd_clean_loss.backward(retain_graph=self.enable_fdist)
            else:
                kd_clean_loss.backward()

        # ImageNet feature distance
        if self.enable_fdist:
            if (self.two_step_kd == False) or (self.kd_backbone != 'mit_b0'):
                feat_loss, feat_log = self.calc_feat_dist(img, gt_semantic_seg,
                                                        src_feat)
                log_vars.update(add_prefix(feat_log, 'src'))
                feat_loss.backward()
                if self.print_grad_magnitude:
                    params = self.get_model().backbone.parameters()
                    fd_grads = [
                        p.grad.detach() for p in params if p.grad is not None
                    ]
                    fd_grads = [g2 - g1 for g1, g2 in zip(seg_grads, fd_grads)]
                    grad_mag = calc_grad_magnitude(fd_grads)
                    mmcv.print_log(f'Fdist Grad.: {grad_mag}', 'mmseg')

                # feature distance for one-stage KD
                if (self.kd == True) and (self.two_step_kd == False) and ('ResNet' in self.kd_backbone):
                    kd_feat_loss, kd_feat_log = self.calc_kd_feat_dist(img, gt_semantic_seg,
                                                                    kd_src_feat)
                    log_vars.update(add_prefix(kd_feat_log, 'kd.src'))
                    kd_feat_loss.backward()

                elif (self.kd == True) and (self.two_step_kd == False) and ('mit' in self.kd_backbone):
                    if self.kd_backbone != 'mit_b0':
                        kd_feat_loss, kd_feat_log = self.calc_feat_dist(img, gt_semantic_seg,
                                                                        kd_src_feat)
                        log_vars.update(add_prefix(kd_feat_log, 'kd.src'))
                        kd_feat_loss.backward()

        del src_feat, clean_loss
        if (self.kd == True) and (self.two_step_kd == False):
            del kd_src_feat, kd_clean_loss

        if self.enable_fdist:
            if (self.two_step_kd == False) or (self.kd_backbone != 'mit_b0'):
                del feat_loss

            if (self.kd == True) and (self.two_step_kd == False) and ('ResNet' in self.kd_backbone):
                    del kd_feat_loss
            elif (self.kd == True) and (self.two_step_kd == False) and ('mit' in self.kd_backbone):
                if self.kd_backbone != 'mit_b0':
                    del kd_feat_loss

        pseudo_label, pseudo_weight = None, None
        if not self.source_only:
            # Generate pseudo-label
            for m in self.get_ema_model().modules():
                if isinstance(m, _DropoutNd):
                    m.training = False
                if isinstance(m, DropPath):
                    m.training = False
            torch.cuda.empty_cache()
            with torch.no_grad():
                ema_logits = self.get_ema_model().generate_pseudo_label(
                    target_img, target_img_metas)
            seg_debug['Target'] = self.get_ema_model().debug_output

            pseudo_label, pseudo_weight = self.get_pseudo_label_and_weight(
                ema_logits)
            del ema_logits

            pseudo_weight = self.filter_valid_pseudo_region(
                pseudo_weight, valid_pseudo_mask)
            gt_pixel_weight = torch.ones((pseudo_weight.shape), device=dev)

            # Apply mixing
            mixed_img, mixed_lbl = [None] * batch_size, [None] * batch_size
            mixed_seg_weight = pseudo_weight.clone()
            mix_masks = get_class_masks(gt_semantic_seg)

            for i in range(batch_size):
                strong_parameters['mix'] = mix_masks[i]
                mixed_img[i], mixed_lbl[i] = strong_transform(
                    strong_parameters,
                    data=torch.stack((img[i], target_img[i])),
                    target=torch.stack(
                        (gt_semantic_seg[i][0], pseudo_label[i])))
                _, mixed_seg_weight[i] = strong_transform(
                    strong_parameters,
                    target=torch.stack((gt_pixel_weight[i], pseudo_weight[i])))
            del gt_pixel_weight
            mixed_img = torch.cat(mixed_img)
            mixed_lbl = torch.cat(mixed_lbl)

            # Train on mixed images
            mix_losses, mix_seg_logits, mix_seg_logits_resize = self.get_model().forward_train(
                mixed_img,
                img_metas,
                mixed_lbl,
                seg_weight=mixed_seg_weight,
                return_feat=False,
            )
            seg_debug['Mix'] = self.get_model().debug_output

            # inconsistency-based weighted CE loss (if self.weighted_loss == True)
            if self.two_step_kd == True:
                mixed_lbl_ignore = mixed_lbl != 255 # False for label=255, (2,1,1024,1024)

            if (self.two_step_kd == True) and (self.weighted_loss == True):
                if self.dataset == None:
                    raise ValueError('dataset should be determined to define weighted loss')

                if mixed_lbl.dim() == 4:
                    mixed_lbl_2d = mixed_lbl.squeeze(1)
                    mixed_lbl_ignore_2d = mixed_lbl_ignore.squeeze(1)
                else:
                    mixed_lbl_2d = mixed_lbl
                    mixed_lbl_ignore_2d = mixed_lbl_ignore
                mixed_lbl_one_hot = torch.nn.functional.one_hot(
                    (mixed_lbl_ignore_2d * mixed_lbl_2d).long(),
                    num_classes=19).permute(0, 3, 1, 2)

                if self.dataset == "gta2cs":
                    if self.kd_backbone == 'mit_b0':
                        object_loss_weight_gta2cs = torch.tensor([0.407078375,0.787124143,0.784526243,0.760684408,1.843204521,0.546953361,1.999287736,2.028680439,0.749921656,0.456394453,0.363635287,1.964961740,0.471206914,0.797943390,2.057652261,2.013533759,0.167938787,0.225305644,0.573966882], requires_grad=False, device=dev).reshape(1,19,1,1) # inconsistency between B5 teacher and B0 student on target images (computed by inconsistency.py from s2_kd run 260528_1707)
                    current_object_loss_weight = object_loss_weight_gta2cs
                else:
                    raise ValueError('wrong dataset is given')

                mixed_lbl_ignore_mask = mixed_lbl_ignore_2d
                object_loss_weight_map = torch.sum(
                    mixed_lbl_ignore_mask * (current_object_loss_weight * mixed_lbl_one_hot),
                    dim=1)
                # comment below to make uniform CE
                mix_losses['decode.loss_seg'] = (2 - object_loss_weight_map.detach()) * mix_losses['decode.loss_seg']

            mix_losses = add_prefix(mix_losses, 'mix')
            mix_loss, mix_log_vars = self._parse_losses(mix_losses)
            log_vars.update(mix_log_vars)
            if self.two_step_kd == False:
                mix_loss.backward()
            else:
                mix_loss.backward(retain_graph=True)

            # KL loss (from teacher to student, 1024, 1024 with ignore mask)
            if self.two_step_kd == True:
                KL = torch.nn.KLDivLoss(reduce=False)
                ema_mix_losses, ema_mix_seg_logits, ema_mix_seg_logits_resize = self.get_ema_model().forward_train(
                    mixed_img, img_metas, mixed_lbl, seg_weight=mixed_seg_weight, return_feat=True)
                mix_kl_loss = KL(F.log_softmax(mix_seg_logits_resize, dim=1),
                                    F.softmax(ema_mix_seg_logits_resize.detach(), dim=1)) # (2,19,1024,1024)

                # inconsistency-based weighted KL loss (channel-wise)
                if self.weighted_loss == True:
                    mix_kl_loss = (mixed_lbl_ignore.detach() * (current_object_loss_weight * mix_kl_loss)).permute(0,2,3,1).reshape(-1, 19) # (2*1024*1024,19)
                # uniform KL loss
                else:
                    mix_kl_loss = (mixed_lbl_ignore.detach() * mix_kl_loss).permute(0,2,3,1).reshape(-1, 19) # (2*1024*1024,19)

                mix_kl_loss = mix_kl_loss.sum() / mix_kl_loss.size(0)
                mix_kl_loss.backward()
                mix_kl_losses = dict()
                mix_kl_losses['loss_kl_kd'] = mix_kl_loss.item()
                mix_kl_losses = add_prefix(mix_kl_losses, 'mix')
                log_vars.update(mix_kl_losses)

        # Masked Training
        if self.enable_masking and self.mask_mode.startswith('separate'):
            masked_loss, masked_seg_logits, masked_seg_logits_resize = self.mic(self.get_model(), img, img_metas,
                                   gt_semantic_seg, target_img,
                                   target_img_metas, valid_pseudo_mask,
                                   pseudo_label, pseudo_weight)
            seg_debug.update(self.mic.debug_output)
            masked_loss = add_prefix(masked_loss, 'masked')
            masked_loss, masked_log_vars = self._parse_losses(masked_loss)
            log_vars.update(masked_log_vars)
            masked_loss.backward()

        # Train on mixed images (KD student model)
        if (self.kd == True) and (self.two_step_kd == False):
            # CE loss (from teacher to small student)
            kd_mix_losses, kd_mix_seg_logits, kd_mix_seg_logits_resize = self.get_kd_model().forward_train(
                mixed_img, img_metas, mixed_lbl, pseudo_weight, return_feat=True)
            kd_mix_losses.pop('features')
            kd_mix_losses = add_prefix(kd_mix_losses, 'kd.mix')
            kd_mix_loss, kd_mix_log_vars = self._parse_losses(kd_mix_losses)
            log_vars.update(kd_mix_log_vars)
            kd_mix_loss.backward(retain_graph=True) #True to enable KL loss

            # KL loss (from teacher to small student)
            KL = torch.nn.KLDivLoss(reduce=False)
            ema_mix_losses, ema_mix_seg_logits, ema_mix_seg_logits_resize = self.get_ema_model().forward_train(
                mixed_img, img_metas, mixed_lbl, pseudo_weight, return_feat=True)

            mixed_lbl_ignore = mixed_lbl != 255 # False for label=255, (2,1,1024,1024)
            kd_mix_kl_loss = KL(F.log_softmax(kd_mix_seg_logits_resize, dim=1), 
                                F.softmax(ema_mix_seg_logits_resize.detach(), dim=1)) # (2,19,1024,1024)
            kd_mix_kl_loss = (mixed_lbl_ignore.detach() * kd_mix_kl_loss).permute(0,2,3,1).reshape(-1, 19) # (2*1024*1024,19)
            kd_mix_kl_loss = kd_mix_kl_loss.sum() / kd_mix_kl_loss.size(0)
            kd_mix_kl_loss.backward()

            kd_mix_kl_losses = dict()
            kd_mix_kl_losses['loss_kl_kd'] = kd_mix_kl_loss.item()
            kd_mix_kl_losses = add_prefix(kd_mix_kl_losses, 'mix')
            log_vars.update(kd_mix_kl_losses)

            #""" measure inconsistency (first stage)
            with torch.no_grad():
                target_losses, target_seg_logits, target_seg_logits_resize = self.get_model().forward_train(
                    target_img, target_img_metas, mixed_lbl, pseudo_weight, return_feat=True)
                ema_target_losses, ema_target_seg_logits, ema_target_seg_logits_resize = self.get_ema_model().forward_train(
                    target_img, target_img_metas, mixed_lbl, pseudo_weight, return_feat=True)
                kd_target_losses, kd_target_seg_logits, kd_target_seg_logits_resize = self.get_kd_model().forward_train(
                    target_img, target_img_metas, mixed_lbl, pseudo_weight, return_feat=True)

                object_inconsistency_from_teacher, object_num_from_teacher = object_wise_inconsistency(ema_target_seg_logits_resize.detach(), kd_target_seg_logits_resize.detach())#, mixed_lbl.detach())
                object_inconsistency_from_teacher = add_prefix(object_inconsistency_from_teacher, 'kd.target.decode.inconsistency_teacher')
                object_num_from_teacher = add_prefix(object_num_from_teacher, 'kd.target.decode.num_teacher')
                log_vars.update(object_inconsistency_from_teacher)
                log_vars.update(object_num_from_teacher)

                object_inconsistency_from_student, object_num_from_student = object_wise_inconsistency(target_seg_logits_resize.detach(), kd_target_seg_logits_resize.detach())#, mixed_lbl.detach())
                object_inconsistency_from_student = add_prefix(object_inconsistency_from_student, 'kd.target.decode.inconsistency_student')
                object_num_from_student = add_prefix(object_num_from_student, 'kd.target.decode.num_student')
                log_vars.update(object_inconsistency_from_student)
                log_vars.update(object_num_from_student)
            #"""

            # Masked Training
            if self.enable_masking and self.mask_mode.startswith('separate'):
                kd_masked_loss, kd_masked_seg_logits, kd_masked_seg_logits_resize = self.mic(self.get_kd_model(), img, img_metas,
                                    gt_semantic_seg, target_img,
                                    target_img_metas, valid_pseudo_mask,
                                    pseudo_label, pseudo_weight)
                kd_masked_loss = add_prefix(kd_masked_loss, 'kd.masked')
                kd_masked_loss, kd_masked_log_vars = self._parse_losses(kd_masked_loss)
                log_vars.update(kd_masked_log_vars)
                kd_masked_loss.backward()

        if self.local_iter % self.debug_img_interval == 0 and \
                not self.source_only:
            out_dir = os.path.join(self.train_cfg['work_dir'], 'debug')
            os.makedirs(out_dir, exist_ok=True)
            vis_img = torch.clamp(denorm(img, means, stds), 0, 1)
            vis_trg_img = torch.clamp(denorm(target_img, means, stds), 0, 1)
            vis_mixed_img = torch.clamp(denorm(mixed_img, means, stds), 0, 1)
            for j in range(batch_size):
                rows, cols = 2, 5
                fig, axs = plt.subplots(
                    rows,
                    cols,
                    figsize=(3 * cols, 3 * rows),
                    gridspec_kw={
                        'hspace': 0.1,
                        'wspace': 0,
                        'top': 0.95,
                        'bottom': 0,
                        'right': 1,
                        'left': 0
                    },
                )
                subplotimg(axs[0][0], vis_img[j], 'Source Image')
                subplotimg(axs[1][0], vis_trg_img[j], 'Target Image')
                subplotimg(
                    axs[0][1],
                    gt_semantic_seg[j],
                    'Source Seg GT',
                    cmap='cityscapes')
                subplotimg(
                    axs[1][1],
                    pseudo_label[j],
                    'Target Seg (Pseudo) GT',
                    cmap='cityscapes')
                subplotimg(axs[0][2], vis_mixed_img[j], 'Mixed Image')
                subplotimg(
                    axs[1][2], mix_masks[j][0], 'Domain Mask', cmap='gray')
                # subplotimg(axs[0][3], pred_u_s[j], "Seg Pred",
                #            cmap="cityscapes")
                if mixed_lbl is not None:
                    subplotimg(
                        axs[1][3], mixed_lbl[j], 'Seg Targ', cmap='cityscapes')
                subplotimg(
                    axs[0][3],
                    mixed_seg_weight[j],
                    'Pseudo W.',
                    vmin=0,
                    vmax=1)
                if self.debug_fdist_mask is not None:
                    subplotimg(
                        axs[0][4],
                        self.debug_fdist_mask[j][0],
                        'FDist Mask',
                        cmap='gray')
                if self.debug_gt_rescale is not None:
                    subplotimg(
                        axs[1][4],
                        self.debug_gt_rescale[j],
                        'Scaled GT',
                        cmap='cityscapes')
                for ax in axs.flat:
                    ax.axis('off')
                plt.savefig(
                    os.path.join(out_dir,
                                 f'{(self.local_iter + 1):06d}_{j}.png'))
                plt.close()

        if self.local_iter % self.debug_img_interval == 0:
            out_dir = os.path.join(self.train_cfg['work_dir'], 'debug')
            os.makedirs(out_dir, exist_ok=True)
            if seg_debug['Source'] is not None and seg_debug:
                if 'Target' in seg_debug:
                    seg_debug['Target']['Pseudo W.'] = mixed_seg_weight.cpu(
                    ).numpy()
                for j in range(batch_size):
                    cols = len(seg_debug)
                    rows = max(len(seg_debug[k]) for k in seg_debug.keys())
                    fig, axs = plt.subplots(
                        rows,
                        cols,
                        figsize=(5 * cols, 5 * rows),
                        gridspec_kw={
                            'hspace': 0.1,
                            'wspace': 0,
                            'top': 0.95,
                            'bottom': 0,
                            'right': 1,
                            'left': 0
                        },
                        squeeze=False,
                    )
                    for k1, (n1, outs) in enumerate(seg_debug.items()):
                        for k2, (n2, out) in enumerate(outs.items()):
                            subplotimg(
                                axs[k2][k1],
                                **prepare_debug_out(f'{n1} {n2}', out[j],
                                                    means, stds))
                    for ax in axs.flat:
                        ax.axis('off')
                    plt.savefig(
                        os.path.join(out_dir,
                                     f'{(self.local_iter + 1):06d}_{j}_s.png'))
                    plt.close()
                del seg_debug
        self.local_iter += 1

        return log_vars
