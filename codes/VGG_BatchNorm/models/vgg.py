"""
VGG
"""
import numpy as np
from torch import nn

from utils.nn import init_weights_

# ## Models implementation
def get_number_of_parameters(model):
    parameters_n = 0
    for parameter in model.parameters():
        parameters_n += np.prod(parameter.shape).item()

    return parameters_n


class VGG_A(nn.Module):
    """VGG_A model

    size of Linear layers is smaller since input assumed to be 32x32x3, instead of
    224x224x3
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True):
        super().__init__()

        self.features = nn.Sequential(
            # stage 1
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage5
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes))

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_Light(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        '''
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        # x = self.stage3(x)
        # x = self.stage4(x)
        # x = self.stage5(x)
        x = self.classifier(x.view(-1, 32 * 8 * 8))
        return x


class VGG_A_Dropout(nn.Module):
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.stage5 = nn.Sequential(
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x


class VGG_A_BatchNorm(nn.Module):
    """VGG_A with Batch Normalization after each convolution layer.

    Architecture follows the pattern: Conv2d -> BatchNorm2d -> ReLU -> MaxPool

    BatchNorm helps by:
    - Reducing internal covariate shift
    - Allowing higher learning rates
    - Making the optimization landscape smoother
    - Providing slight regularization
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True, activation='relu'):
        super().__init__()

        act_fn = self._get_activation(activation)

        self.features = nn.Sequential(
            # stage 1
            nn.Conv2d(in_channels=inp_ch, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            act_fn(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            act_fn(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            act_fn(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            act_fn(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            act_fn(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            act_fn(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 5
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            act_fn(),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            act_fn(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes))

        if init_weights:
            self._init_weights()

    @staticmethod
    def _get_activation(name):
        """Factory method for activation functions."""
        activations = {
            'relu': lambda: nn.ReLU(True),
            'leaky_relu': lambda: nn.LeakyReLU(0.1, True),
            'elu': lambda: nn.ELU(True),
        }
        if name not in activations:
            raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
        return activations[name]

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_Configurable(nn.Module):
    """Configurable VGG-A for experiments with activation, dropout, and batch norm.

    This supports all the experiments in Section 1 without needing separate classes.
    """

    def __init__(self, inp_ch=3, num_classes=10, init_weights=True,
                 activation='relu', use_bn=False, use_dropout=False,
                 dropout_rate=0.5):
        super().__init__()

        self.use_bn = use_bn
        self.use_dropout = use_dropout
        act_fn = self._get_activation(activation)

        def conv_block(in_ch, out_ch):
            layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(act_fn())
            return layers

        self.features = nn.Sequential(
            # stage 1
            *conv_block(inp_ch, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 2
            *conv_block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 3
            *conv_block(128, 256),
            *conv_block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 4
            *conv_block(256, 512),
            *conv_block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # stage 5
            *conv_block(512, 512),
            *conv_block(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2))

        classifier_layers = []
        if use_dropout:
            classifier_layers.append(nn.Dropout(dropout_rate))
        classifier_layers.extend([
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(True),
        ])
        if use_dropout:
            classifier_layers.append(nn.Dropout(dropout_rate))
        classifier_layers.extend([
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Linear(512, num_classes),
        ])

        self.classifier = nn.Sequential(*classifier_layers)

        if init_weights:
            self._init_weights()

    @staticmethod
    def _get_activation(name):
        """Factory method for activation functions."""
        activations = {
            'relu': lambda: nn.ReLU(True),
            'leaky_relu': lambda: nn.LeakyReLU(0.1, True),
            'elu': lambda: nn.ELU(True),
        }
        if name not in activations:
            raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
        return activations[name]

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(-1, 512 * 1 * 1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


class VGG_A_Custom(nn.Module):
    """VGG with configurable channel counts per stage.

    Each entry in `channels` defines one stage: Conv2d -> Activation -> MaxPool2d.
    The classifier hidden dimension matches the last channel count.

    Example:
        VGG_A_Custom(channels=[32, 64, 128])   # base (3 stages, ~0.8M params)
        VGG_A_Custom(channels=[64, 128, 256])   # wider (~2.8M params)
    """

    def __init__(self, inp_ch=3, num_classes=10, channels=None,
                 activation='relu', init_weights=True):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128]

        act_fn = VGG_A_Configurable._get_activation(activation)

        stages = []
        in_ch = inp_ch
        for out_ch in channels:
            stages.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            stages.append(act_fn())
            stages.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = out_ch
        self.features = nn.Sequential(*stages)

        # final spatial size after N MaxPool layers: 32 / (2^N)
        final_spatial = 32 // (2 ** len(channels))
        self.fc_in = channels[-1] * final_spatial * final_spatial
        self.hidden_dim = channels[-1]

        self.classifier = nn.Sequential(
            nn.Linear(self.fc_in, self.hidden_dim),
            nn.ReLU(True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(True),
            nn.Linear(self.hidden_dim, num_classes),
        )

        if init_weights:
            self._init_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x.view(x.size(0), -1))
        return x

    def _init_weights(self):
        for m in self.modules():
            init_weights_(m)


if __name__ == '__main__':
    print("VGG_A params:", get_number_of_parameters(VGG_A()))
    print("VGG_A_Light params:", get_number_of_parameters(VGG_A_Light()))
    print("VGG_A_Dropout params:", get_number_of_parameters(VGG_A_Dropout()))
    print("VGG_A_BatchNorm params:", get_number_of_parameters(VGG_A_BatchNorm()))
    print("VGG_A_Configurable (bn+dropout) params:",
          get_number_of_parameters(VGG_A_Configurable(use_bn=True, use_dropout=True)))
    print("VGG_A_Custom [32,64,128] params:", get_number_of_parameters(
        VGG_A_Custom(channels=[32, 64, 128])))
    print("VGG_A_Custom [64,128,256] params:", get_number_of_parameters(
        VGG_A_Custom(channels=[64, 128, 256])))