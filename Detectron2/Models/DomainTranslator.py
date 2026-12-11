from torch import nn
from detectron2.layers import CNNBlockBase

class LRB(nn.Module):
    """
    Lightweight Residual Block (LRB) for the Domain Translator.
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
    
class DomainTranslator(CNNBlockBase):
    """
    Domain Translator (DT): replaces the stem and the first residual stage (res2) of the ResNet backbone,
    mapping the JPEG AI latent representation to the res2 feature space (256 channels, 1/4 of the image resolution).
    Most variants have a BN and 2 blocks of (Transposed conv., BN, and ReLU).

    Architecture (``MODEL.LatentRepBridge.GDTT.arch_idx``):
        0: baseline DT, intermediate channels (in + out) / 2
        1: ProMIC DT: LRB + baseline DT 0
        2: baseline DT variant with intermediate channels = out_channels
        3: LRB + DT 2
        4: MultiScale bridge with 2 upsampling layers
        5: MultiScale bridge with 3 upsampling layers
    """

    def __init__(self, in_channels=160, out_channels=256, cfg_dict=None):
        """
        Args:
            in_channels (int, optional): Input latent representation channels. Defaults to 160.
            out_channels (int, optional): Output mapped latent representation channels. Defaults to 256.
        """
        super().__init__(in_channels, out_channels, 4)
        self.in_channels = in_channels
        
        self.cfg_idx = cfg_dict.MODEL.LatentRepBridge.GDTT.arch_idx
        print("--------------- Domain Translator Configuration Index: ", self.cfg_idx, " ---------------")
        
        self.cfg_dict = cfg_dict
        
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
        # elif self.cfg_idx == 3: # LRB intermediate channels Configuration  (previous numbering)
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
            # MultiScale Configurations
            n_filters_1st_uplayer = 224
            if self.cfg_idx == 4: # Bridge with 2 upsampling layers
                self.bn0 = nn.BatchNorm2d(in_channels)        
                
                self.tconv1 = nn.ConvTranspose2d(
                    in_channels,
                    n_filters_1st_uplayer,
                    kernel_size=3,
                    stride=2,
                    dilation=1,
                    padding=1,
                    bias=True,
                )
                self.bn1 = nn.BatchNorm2d(n_filters_1st_uplayer)
                self.relu1 = nn.ReLU()
                
                self.tconv2 = nn.ConvTranspose2d(
                    n_filters_1st_uplayer,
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
            elif self.cfg_idx == 5: # Bridge with 3 upsampling layers
                self.bn0 = nn.BatchNorm2d(in_channels)        
                
                self.tconv1 = nn.ConvTranspose2d(
                    in_channels,
                    n_filters_1st_uplayer,
                    kernel_size=3,
                    stride=2,
                    dilation=1,
                    padding=1,
                    bias=True,
                )
                self.bn1 = nn.BatchNorm2d(n_filters_1st_uplayer)
                self.relu1 = nn.ReLU()

                self.tconv2 = nn.ConvTranspose2d(
                    n_filters_1st_uplayer,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    dilation=1,
                    padding=0,
                    output_padding=0,
                    bias=True,
                )
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.relu2 = nn.ReLU()

                self.tconv3 = nn.ConvTranspose2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    dilation=1,
                    padding=0,
                    output_padding=1,
                    bias=True,
                )
                self.bn3 = nn.BatchNorm2d(out_channels)
                self.relu3 = nn.ReLU()
            else:
                raise ValueError(f"Invalid Domain Translator arch_idx: {self.cfg_idx}. Must be one of 0, 1, 2, 3, 4, 5.")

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
        # MultiScale Configurations
        elif self.cfg_idx == 4:
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        elif self.cfg_idx == 5:
            x = self.bn0(x)
            x = self.tconv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.tconv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
            x = self.tconv3(x)
            x = self.bn3(x)
            x = self.relu3(x)
            
        return x

# Register in cdip-detectron2 so ResNet_LatRep can build the DT without importing this project
from detectron2.modeling.backbone.resnet import DOMAIN_TRANSLATOR_REGISTRY
DOMAIN_TRANSLATOR_REGISTRY.register(DomainTranslator)
