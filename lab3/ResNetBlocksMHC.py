import math

import torch
import torch.nn as nn
from torch.nn.functional import conv2d as F_conv2d

MHC_NUM_STREAMS     = 4
MHC_SINKHORN_ITERS  = 3
MHC_INIT_DIAG       = 0.95

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)


def sinkhorn_knopp(theta, num_iters=MHC_SINKHORN_ITERS):

    A = torch.exp(theta - theta.max())

    for _ in range(num_iters):
        A = A/A.sum(dim=1, keepdim=True)
        A = A/A.sum(dim=0, keepdim=True)

    return A


class MHCShortcut(nn.Module):

    def __init__(self, channels, num_streams=MHC_NUM_STREAMS, num_iters=MHC_SINKHORN_ITERS, init_diag=MHC_INIT_DIAG):

        super(MHCShortcut, self).__init__()

        assert channels % num_streams == 0, 'Number of channels (%d) must be divisible by the number of streams (%d)'%(channels, num_streams)
        assert 1.0/num_streams < init_diag < 1.0, 'init_diag must be in (1/N, 1)'

        self.num_streams = num_streams
        self.num_iters   = num_iters

        a = math.log(init_diag*(num_streams - 1)/(1.0 - init_diag))
        self.theta = nn.Parameter(a*torch.eye(num_streams))

    def mixing_matrix(self):

        return sinkhorn_knopp(self.theta, self.num_iters)

    def forward(self, x):

        C = x.size(1)
        W = self.mixing_matrix().to(x.dtype)

        G = C//self.num_streams
        eye = torch.eye(G, dtype=x.dtype, device=x.device)
        weight = (W[:, None, :, None]*eye[None, :, None, :]).reshape(C, C, 1, 1)

        return F_conv2d(x, weight)

    def extra_repr(self):

        return 'num_streams={}, sinkhorn_iters={}'.format(self.num_streams, self.num_iters)


class BasicBlockMHC(nn.Module):

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1, norm_layer=None, activation=nn.ReLU,
                 init_diag=MHC_INIT_DIAG, num_streams=MHC_NUM_STREAMS):

        super(BasicBlockMHC, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1      = conv3x3(inplanes, planes, stride)
        self.bn1        = norm_layer(planes)
        self.relu       = activation(inplace=True)
        self.conv2      = conv3x3(planes, planes)
        self.bn2        = norm_layer(planes)
        self.downsample = downsample
        self.stride     = stride

        if self.downsample is None:
            self.mhc = MHCShortcut(planes, num_streams=num_streams, init_diag=init_diag)

        else:
            self.mhc = None

    def forward(self, x):

        if self.downsample is not None:
            identity = self.downsample(x)

        else:
            identity = self.mhc(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


def mhc_summary(model):

    lines = []

    for name, module in model.named_modules():

        if isinstance(module, MHCShortcut):
            with torch.no_grad():
                W = module.mixing_matrix().cpu()
            lines.append('{:s}: mean diag {:.3f}, min diag {:.3f}, max off-diag {:.3f}'.format(name, W.diag().mean().item(), W.diag().min().item(), (W - torch.diag(W.diag())).max().item()))

    return '\n'.join(lines)
