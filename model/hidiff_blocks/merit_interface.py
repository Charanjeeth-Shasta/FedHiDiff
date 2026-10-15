"""

Wraps the official MERIT_Cascaded architecture (Rahman & Marculescu, MIDL 2023,
https://github.com/SLDGroup/MERIT) to match the interface HiDiff's BBDM training
loop expects: forward(x, mask=None) -> (feature_list, logits, prior_loss).

The stock MERIT_Cascaded.forward() only returns 4 upsampled prediction maps
(p1..p4) and never exposes intermediate decoder features or a loss. HiDiff's own
`external.merit.networks` module (referenced in their code, never publicly
released) must add exactly this. This file reimplements forward() to expose what's
needed, reusing every other stock class (backbone, decoder, weights) unmodified.

Requires the stock MERIT repo vendored at model/hidiff_blocks/merit/ (its lib/
folder contents, keeping MERIT's own structure, e.g. merit/networks.py,
merit/maxxvit_4out.py, merit/decoders.py, merit/models_timm/...).
"""

import itertools

import sys, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

_merit_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'merit')
if _merit_dir not in sys.path:
    sys.path.insert(0, _merit_dir)

from .merit.lib.networks import MERIT_Cascaded


class DiceLoss(nn.Module):
    """Ported unchanged from MERIT's own utils/utils.py."""

    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        return torch.cat(tensor_list, dim=1).float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        return 1 - loss

    def forward(self, inputs, target, weight=None, softmax=False, valid_classes=None):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), (
            f"predict {inputs.size()} & target {target.size()} shape do not match"
        )
        classes = list(range(self.n_classes)) if valid_classes is None else list(valid_classes)
        loss = 0.0
        for i in classes:
            loss += self._dice_loss(inputs[:, i], target[:, i]) * weight[i]
        return loss / len(classes)


class MeritInterface(MERIT_Cascaded):
    """
    Drop-in replacement for HiDiff's unreleased `external.merit.networks.MERIT_Cascaded`.

    forward(x, mask=None) returns:
      - feature_list: [feat_finest, ..., feat_coarsest] - 4 decoder feature maps
        (channels [96, 192, 384, 768] for model_scale='small'), taken from the
        final (stage-2, feedback-refined) decoder pass. feature_list[3] (coarsest,
        768ch) is meant for HiDiff's bottleneck cross-attention injection (BX-Former);
        feature_list[0:3] for the 3 encoder-stage concat injections.
      - logits: sum of all 4 multi-scale predictions (p1+p2+p3+p4), used as
        softmax(logits) -> the Bernoulli/Binomial prior mask `p`.
        ASSUMPTION FLAG: HiDiff's own merged version of this file isn't public,
        so this specific choice (full sum, vs. e.g. p4 alone) is my best guess,
        not a confirmed fact - revisit if training behaves oddly early on.
      - prior_loss: the MUTATION loss from MERIT's own training script (trainer.py) -
        0.3*CrossEntropy + 0.7*Dice, summed over all 15 non-empty subsets of
        {p1,p2,p3,p4}. None if mask is not given (e.g. at inference).
    """

    def __init__(self, n_class=1, img_size_s1=(256, 256), img_size_s2=(224, 224),
                 model_scale="small", decoder_aggregation="additive", interpolation="bilinear"):
        super().__init__(
            n_class=n_class, img_size_s1=img_size_s1, img_size_s2=img_size_s2,
            model_scale=model_scale, decoder_aggregation=decoder_aggregation,
            interpolation=interpolation,
        )
        self.ce_loss = CrossEntropyLoss()
        self.dice_loss = DiceLoss(n_class)

    def forward(self, x, mask=None, valid_classes=None):
        if x.size()[1] == 1:
            x = self.conv(x)

        # --- stage 1 (identical to stock MERIT_Cascaded.forward) ---
        if x.shape[2] % 14 != 0:
            f1 = self.backbone1(F.interpolate(x, size=self.img_size_s1, mode=self.interpolation))
        else:
            f1 = self.backbone2(F.interpolate(x, size=self.img_size_s1, mode=self.interpolation))

        x11_o, x12_o, x13_o, x14_o = self.decoder(f1[3], [f1[2], f1[1], f1[0]])

        p11 = self.out_head1(x11_o)
        p12 = self.out_head2(x12_o)
        p13 = self.out_head3(x13_o)
        p14 = self.out_head4(x14_o)

        p14_in = self.sigmoid(self.out_head4_in(x14_o))

        p11 = F.interpolate(p11, scale_factor=32, mode=self.interpolation)
        p12 = F.interpolate(p12, scale_factor=16, mode=self.interpolation)
        p13 = F.interpolate(p13, scale_factor=8, mode=self.interpolation)
        p14 = F.interpolate(p14, scale_factor=4, mode=self.interpolation)
        p14_in = F.interpolate(p14_in, scale_factor=4, mode=self.interpolation)

        x_in = x * p14_in

        # --- stage 2 (feedback-refined pass) ---
        if x.shape[2] % 14 != 0:
            f2 = self.backbone2(F.interpolate(x_in, size=self.img_size_s2, mode=self.interpolation))
        else:
            f2 = self.backbone1(F.interpolate(x_in, size=self.img_size_s2, mode=self.interpolation))

        skip1_0 = F.interpolate(f1[0], size=f2[0].shape[-2:], mode=self.interpolation)
        skip1_1 = F.interpolate(f1[1], size=f2[1].shape[-2:], mode=self.interpolation)
        skip1_2 = F.interpolate(f1[2], size=f2[2].shape[-2:], mode=self.interpolation)
        skip1_3 = F.interpolate(f1[3], size=f2[3].shape[-2:], mode=self.interpolation)

        x21_o, x22_o, x23_o, x24_o = self.decoder(
            f2[3] + skip1_3, [f2[2] + skip1_2, f2[1] + skip1_1, f2[0] + skip1_0]
        )

        p21 = self.out_head1(x21_o)
        p22 = self.out_head2(x22_o)
        p23 = self.out_head3(x23_o)
        p24 = self.out_head4(x24_o)

        p21 = F.interpolate(p21, size=p11.shape[-2:], mode=self.interpolation)
        p22 = F.interpolate(p22, size=p12.shape[-2:], mode=self.interpolation)
        p23 = F.interpolate(p23, size=p13.shape[-2:], mode=self.interpolation)
        p24 = F.interpolate(p24, size=p14.shape[-2:], mode=self.interpolation)

        p1 = p11 + p21
        p2 = p12 + p22
        p3 = p13 + p23
        p4 = p14 + p24

        # --- new: expose what HiDiff needs, on top of the stock computation above ---
        feature_list = [x24_o, x23_o, x22_o, x21_o]  # finest -> coarsest
        logits = p1 + p2 + p3 + p4

        prior_loss = None
        if mask is not None:
            prior_loss = self._mutation_loss([p1, p2, p3, p4], mask, valid_classes)

        return feature_list, logits, prior_loss

    def _mutation_loss(self, predictions, mask, valid_classes=None):
        """0.3*CE + 0.7*Dice, summed over every non-empty subset of {p1,p2,p3,p4},
        subset members summed before computing the loss. Formula ported unchanged
        from MERIT's own trainer.py (the MUTATION loss)."""
        total_loss = 0.0
        indices = range(len(predictions))
        for r in range(1, len(predictions) + 1):
            for subset in itertools.combinations(indices, r):
                combined = sum(predictions[i] for i in subset)
                loss_ce = self.ce_loss(combined, mask.long())
                loss_dice = self.dice_loss(combined, mask, softmax=True, valid_classes=valid_classes)
                total_loss += 0.3 * loss_ce + 0.7 * loss_dice
        return total_loss