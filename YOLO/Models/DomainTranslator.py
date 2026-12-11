import torch
from torch import nn
import torch.nn.functional as F
# from CoMBINNe.Compressed_Dom_Processing.Segmentation.SAM2.Models.sop_prim import DecoderSOPPrim

class LRB(nn.Module):
    """
    Lightweight Residual Block (LRB) for the Latent Representation Bridge.
    """
    
    def __init__(self, in_channels, out_channels):
        """
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 
                              out_channels, 
                              kernel_size=1, 
                              stride=1, 
                              padding=0, 
                              dilation=1, 
                              groups=1, 
                              bias=True, 
                              padding_mode='zeros', 
                              device=None, 
                              dtype=None)
        self.relu = nn.ReLU()
        
    def forward(self, x_in):
        x = self.conv(x_in)
        x = self.relu(x)
        x = x + x_in
        return x
    
class conv2x2_pxl2(nn.Module):
    def __init__(self, in_chs, out_chs, stride=1, groups=1, bias=True):
        super(conv2x2_pxl2, self).__init__()
        self.conv = nn.Conv2d(in_chs,
                            out_chs * 4,
                            kernel_size=2,
                            stride=stride,
                            groups=groups,
                            padding=0,
                            bias=bias)
        self.pxl = nn.PixelShuffle(2)

    def forward(self, x):
        x = nn.functional.pad(x, (0, 1, 0, 1), "constant", 0)
        x = self.conv(x)
        x = self.pxl(x)
        return x

def conv3x3(in_chs, out_chs, stride=2, groups=1, bias=True):
    return  nn.Conv2d(in_chs,
                   out_chs,
                   kernel_size=3,
                   stride=stride,
                   groups=groups,
                   padding=1,
                   bias=bias)    
    
class LightResidualBlock(nn.Module):
    '''Residual block with one_Conv
    ---Conv-ReLU-+-
         |_______|
    '''
    def __init__(self, planes):
        super(LightResidualBlock, self).__init__()
        self.conv1 = conv3x3(planes, planes, stride=1)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        return out + x

class DomainTranslator(nn.Module):
    """
    Novel Latent Representation Bridge stem (layers before the first residual block),
    with a BN, 2 blocks of (Transposed conv., BN, and Relu).
    Used to convert the latent representation to a 256x160x160 tensor.

    Architecture (``cfg_dict["arch_idx"]``):
        0: baseline DT, intermediate channels (in + out) / 2
        1: ProMIC DT: LRB + baseline DT 0
        2: baseline DT variant with intermediate channels = out_channels
        3: LRB + DT 2
    """

    def __init__(self, in_channels=160, out_channels=256, cfg_dict={"arch_idx": 0}):
        """
        Args:
            in_channels (int, optional): Input latent representation channels. Defaults to 160.
            out_channels (int, optional): Output mapped latent representation channels. Defaults to 256.
        """
        super().__init__()
        self.in_channels = in_channels
        
        self.cfg_idx = cfg_dict["arch_idx"]
        
        # if self.cfg_idx == 0: # Base Configuration  (previous numbering)
        if self.cfg_idx == 2: # Baseline DT variant, intermediate channels = out_channels
            self.bn0 = nn.BatchNorm2d(in_channels)        
            
            self.tconv1 = nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=1,
                bias=True,
            )
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu1 = nn.ReLU()
            self.tconv2 = nn.ConvTranspose2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=0,
                output_padding=1,
                bias=True,
            )
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu2 = nn.ReLU()
        # elif self.cfg_idx == 1: # LRB Configuration  (previous numbering)
        elif self.cfg_idx == 3: # LRB DT variant, intermediate channels = out_channels
            self.LRB = LRB(in_channels, in_channels)
            
            self.bn0 = nn.BatchNorm2d(in_channels)        
            self.tconv1 = nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=1,
                bias=True,
            )
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.relu1 = nn.ReLU()
            self.tconv2 = nn.ConvTranspose2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=0,
                output_padding=1,
                bias=True,
            )
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu2 = nn.ReLU()
        # elif self.cfg_idx == 2: # Baseline Configuration | Based on J. Ascenso  (previous numbering)
        elif self.cfg_idx == 0: # Baseline DT, intermediate channels (in + out) / 2 (paper)
            self.bn0 = nn.BatchNorm2d(in_channels)        
            
            intermediate_channels = in_channels + ((out_channels - in_channels) // 2)
            self.tconv1 = nn.ConvTranspose2d(
                in_channels,
                intermediate_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=1,
                bias=True,
            )
            self.bn1 = nn.BatchNorm2d(intermediate_channels)
            self.relu1 = nn.ReLU()
            self.tconv2 = nn.ConvTranspose2d(
                intermediate_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=0,
                output_padding=1,
                bias=True,
            )
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu2 = nn.ReLU()
        # elif self.cfg_idx == 3: # LRB with intermediate channels Configuration  (previous numbering)
        elif self.cfg_idx == 1: # ProMIC DT: LRB + intermediate channels (in + out) / 2 (paper)
            self.LRB = LRB(in_channels, in_channels)
            
            self.bn0 = nn.BatchNorm2d(in_channels)
            intermediate_channels = in_channels + ((out_channels - in_channels) // 2)
            self.tconv1 = nn.ConvTranspose2d(
                in_channels,
                intermediate_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=1,
                bias=True,
            )
            self.bn1 = nn.BatchNorm2d(intermediate_channels)
            self.relu1 = nn.ReLU()
            self.tconv2 = nn.ConvTranspose2d(
                intermediate_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                dilation=1,
                padding=0,
                output_padding=1,
                bias=True,
            )
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu2 = nn.ReLU()
        else:
            raise ValueError(f"Invalid configuration index: {self.cfg_idx}. "
                             "Valid indices are 0, 1, 2 and 3.")
        
    def forward(self, x):
        # if self.cfg_idx == 0:  (previous numbering)
        if self.cfg_idx == 2:
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        # elif self.cfg_idx == 1:  (previous numbering)
        elif self.cfg_idx == 3:
            x = self.LRB(x)
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        # elif self.cfg_idx == 2:  (previous numbering)
        elif self.cfg_idx == 0:
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        # elif self.cfg_idx == 3:  (previous numbering)
        elif self.cfg_idx == 1:
            x = self.LRB(x)
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        return x