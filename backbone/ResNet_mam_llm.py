# Copyright 2022-present, Lorenzo Bonicelli, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import avg_pool2d, relu

from backbone import MammothBackbone
from backbone.utils.llama import LLaMATransformer


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> F.conv2d:
    """
    Instantiates a 3x3 convolutional layer with no bias.

    Args:
        in_planes: number of input channels
        out_planes: number of output channels
        stride: stride of the convolution

    Returns:
        convolutional layer
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    """
    The basic block of ResNet.
    """
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        """
        Instantiates the basic block of the network.

        Args:
            in_planes: the number of input channels
            planes: the number of channels (to be possibly expanded)
        """
        super(BasicBlock, self).__init__()
        self.return_prerelu = False
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute a forward pass.

        Args:
            x: input tensor (batch_size, input_size)

        Returns:
            output tensor (10)
        """
        out = relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)

        if self.return_prerelu:
            self.prerelu = out.clone()

        out = relu(out)
        return out

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )
    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += self.shortcut(x)

        out = self.relu(out)



        return out

class ResNetMamLLM(MammothBackbone):
    """
    ResNet network architecture. Designed for complex norm_datasets.
    """

    def __init__(self, block: BasicBlock, num_blocks: List[int],
                 num_classes: int, nf: int, llm_block: str, llm_pretrain='True',
                 insertion_layer='layer4',
                 llama_config={"dim": 4096, "multiple_of": 1024,
                               "n_heads": 32, "n_layers": 32, "norm_eps": 1.0e-5,
                               "vocab_size": -1, "first_layer": 31, "n_kv_heads": 8,
                               "ffn_dim_multiplier": 1.3}) -> None:
        """
        Instantiates the layers of the network.

        Args:
            block: the basic ResNet block
            num_blocks: the number of blocks per layer
            num_classes: the number of output classes
            nf: the number of filters
        """
        super(ResNetMamLLM, self).__init__()
        self.return_prerelu = False
        self.in_planes = nf
        self.block = block
        self.num_classes = num_classes
        self.nf = nf
        self.conv1 = conv3x3(3, nf * 1)
        self.bn1 = nn.BatchNorm2d(nf * 1)
        self.layer1 = self._make_layer(block, nf * 1, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, nf * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, nf * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, nf * 8, num_blocks[3], stride=2)

        self.insertion_layer = insertion_layer

        # embed_dim = flattened spatial size at the chosen insertion layer
        # layout: (num_classes, insertion_layer) -> channels * H * W
        _embed_dim_map = {
            # CelebA (2 cls, ~96x96 input): layer4=512x12x12, layer3=256x24x24, layer2=128x48x48
            (2,   'layer4'): 73728,
            (2,   'layer3'): 147456,
            (2,   'layer2'): 294912,
            # CIFAR10 (10 cls, 32x32 input): layer4=512x4x4, layer3=256x8x8, layer2=128x16x16
            (10,  'layer4'): 8192,
            (10,  'layer3'): 16384,
            (10,  'layer2'): 32768,
            # DN4IL / TinyImageNet (100/200 cls, 64x64 input): layer4=512x8x8, etc.
            (100, 'layer4'): 32768,
            (100, 'layer3'): 65536,
            (100, 'layer2'): 131072,
            (200, 'layer4'): 32768,
            (200, 'layer3'): 65536,
            (200, 'layer2'): 131072,
        }
        self.embed_dim = _embed_dim_map.get((num_classes, insertion_layer), 8192)
        print(f"ImLG insertion_layer={insertion_layer}, embed_dim={self.embed_dim}")

        self.feature_dim = nf * 8 * block.expansion  # always 512

        # Option B: for layer2/layer3, p2 must map back to the spatial shape
        # so the remaining ResNet layers can continue. For layer4, p2 maps to 512.
        if insertion_layer == 'layer4':
            self._p2_out_dim = self.feature_dim  # 512 → classifier directly
        else:
            self._p2_out_dim = self.embed_dim    # embed_dim → reshape → remaining layers
            # Precompute spatial shape for reshape in forward
            _C_at_layer = {'layer2': nf * 2, 'layer3': nf * 4}[insertion_layer]
            _spatial = self.embed_dim // _C_at_layer   # H*W
            _H = int(_spatial ** 0.5)
            assert _H * _H == _spatial, \
                f"Non-square spatial dim at {insertion_layer}: embed_dim={self.embed_dim}, C={_C_at_layer}"
            self._insert_C = _C_at_layer
            self._insert_H = _H
            self._insert_W = _H
            print(f"ImLG Option B: p2 outputs {self._p2_out_dim}, reshape to "
                  f"({self._insert_C}, {self._insert_H}, {self._insert_W})")
        self.llm_block = llm_block
        # self.llm = LLaMATransformer(llama_config).cuda()
        # self.llm_dim_mapper1 = nn.Linear(self.embed_dim, 4096, bias=False)
        # self.llm_dim_mapper1 = nn.Linear(4096, self.embed_dim, bias=False)

        if self.llm_block == 'clip':
            from transformers import CLIPModel
            self.llm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            llm_hidden_size = self.llm.config.text_config.hidden_size
            print("Loading CLIP LLM model")
        elif self.llm_block == 'sent_transf':
            from sentence_transformers import SentenceTransformer
            if llm_pretrain == "False":
                self.llm = SentenceTransformer('all-MiniLM-L6-v2')
                print("Reinitializing Sent Transformer LLM model weights")
                for name, param in self.llm.named_parameters():
                    if param.requires_grad:
                        if param.dim() >= 2:  # Check if tensor has 2 or more dimensions
                            nn.init.xavier_uniform_(param)  # Use Xavier initialization for weights
                        else:
                            nn.init.zeros_(param)  # Set biases to zero
                        # if param.dim() >= 2:  # For multi-dimensional tensors (e.g., weight matrices)
                        #     with torch.no_grad():
                        #         param.copy_(param.view(-1)[torch.randperm(param.numel())].view(param.size()))
                        # elif param.dim() == 1:  # For one-dimensional tensors (e.g., biases)
                        #     with torch.no_grad():
                        #         param.copy_(param[torch.randperm(param.size(0))])
            else:
                self.llm = SentenceTransformer('all-MiniLM-L6-v2')
                print("Loading Pretrained Sent Transformer LLM model")
            llm_hidden_size = self.llm.get_sentence_embedding_dimension()
            self.transformer_model = self.llm[0].auto_model
            print("Loading Sent Transformer LLM model")
        elif self.llm_block == 'sent_transf_large':
            from sentence_transformers import SentenceTransformer
            self.llm = SentenceTransformer('all-distilroberta-v1') #('all-roberta-large-v1')
            llm_hidden_size = self.llm.get_sentence_embedding_dimension()
            self.transformer_model = self.llm[0].auto_model
            print("Loading Sent Transformer LARGE LLM model")
        elif self.llm_block == 'code_lm':
            from transformers import AutoModel, AutoTokenizer
            self.llm_tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
            self.llm = AutoModel.from_pretrained("microsoft/codebert-base")
            llm_hidden_size = self.llm.config.hidden_size
            print("Loading CodeBERT model (microsoft/codebert-base)")
        elif self.llm_block == 'proj_only':
            # Projection-only baseline: no LM block, just p1 -> p2 linear layers
            llm_hidden_size = 384  # same hidden dim as MiniLM sent_transf
            self.llm = nn.Identity()
            print("Projection-only baseline: no LM block (p1 -> p2 only)")
        elif self.llm_block == 'sent_transf_shuffle':
            # Weight-shuffled control: pretrained MiniLM weights randomly permuted, then frozen
            from sentence_transformers import SentenceTransformer
            self.llm = SentenceTransformer('all-MiniLM-L6-v2')
            for name, param in self.llm.named_parameters():
                with torch.no_grad():
                    param.copy_(param.view(-1)[torch.randperm(param.numel())].view(param.size()))
            llm_hidden_size = self.llm.get_sentence_embedding_dimension()
            self.transformer_model = self.llm[0].auto_model
            print("Weight-shuffled Sent Transformer: pretrained weights randomly permuted")

        if self.llm_block != 'proj_only':
            for param in self.llm.parameters():
                param.requires_grad = False
        self.llm_dim_mapper1 = nn.Linear(self.embed_dim, llm_hidden_size)
        self.llm_dim_mapper2 = nn.Linear(llm_hidden_size, self._p2_out_dim)

        self.classifier = nn.Linear(nf * 8 * block.expansion, num_classes)

    def get_params(self) -> torch.Tensor:
        """
        Returns all the parameters concatenated in a single tensor.
        :return: parameters tensor (??)
        """
        params = []
        for name, pp in list(self.named_parameters()):
            if not name.startswith("llm."):
                params.append(pp.view(-1))
        return torch.cat(params)

    def set_return_prerelu(self, enable=True):
        self.return_prerelu = enable
        for c in self.modules():
            if isinstance(c, self.block):
                c.return_prerelu = enable

    def _make_layer(self, block: BasicBlock, planes: int,
                    num_blocks: int, stride: int) -> nn.Module:
        """
        Instantiates a ResNet layer.

        Args:
            block: ResNet basic block
            planes: channels across the network
            num_blocks: number of blocks
            stride: stride

        Returns:
            ResNet layer
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _apply_lm(self, proj_in):
        """Run p1 output through the frozen LM block. Returns (B, 1, hidden) → squeeze to (B, hidden)."""
        seq = proj_in.unsqueeze(1)  # B×1×hidden
        if self.llm_block == 'clip':
            out = self.llm.text_model.encoder(inputs_embeds=seq).last_hidden_state
        elif self.llm_block in ('sent_transf', 'sent_transf_large', 'sent_transf_shuffle'):
            out = self.transformer_model(
                inputs_embeds=seq,
                output_hidden_states=False,
                return_dict=True
            ).last_hidden_state
        elif self.llm_block == 'code_lm':
            out = self.llm(
                inputs_embeds=seq,
                output_hidden_states=False,
                return_dict=True
            ).last_hidden_state
        elif self.llm_block == 'proj_only':
            out = seq  # no-op; p1→p2 directly
        return out.squeeze(1)  # B×hidden

    def forward(self, x: torch.Tensor, returnt='out') -> torch.Tensor:
        """
        Compute a forward pass.

        Option B insertion: runs ResNet up to insertion_layer, applies frozen LM block,
        then continues with remaining ResNet layers → avg_pool → classifier.
        For layer4 (default) this is identical to previous behaviour.

        Args:
            x: input tensor (batch_size, *input_shape)
            returnt: 'out', 'features', 'all', or 'full'
        """
        out_0 = self.bn1(self.conv1(x))
        if self.return_prerelu:
            out_0_t = out_0.clone()
        out_0 = relu(out_0)
        if hasattr(self, 'maxpool'):
            out_0 = self.maxpool(out_0)

        out_1 = self.layer1(out_0)
        out_2 = self.layer2(out_1)

        # ── Run layers up to insertion point ──────────────────────────────
        if self.insertion_layer == 'layer2':
            insert_out = out_2                     # B×128×H2×W2
        else:
            out_3 = self.layer3(out_2)
            if self.insertion_layer == 'layer3':
                insert_out = out_3                 # B×256×H3×W3
            else:                                  # layer4
                out_4 = self.layer4(out_3)
                insert_out = out_4                 # B×512×H4×W4

        # ── Apply LM block ────────────────────────────────────────────────
        insert_flat = insert_out.view(insert_out.size(0), -1)   # B×embed_dim
        lm_in  = self.llm_dim_mapper1(insert_flat)              # B×hidden
        lm_out = self._apply_lm(lm_in)                         # B×hidden
        p2_out = self.llm_dim_mapper2(lm_out)                  # B×p2_out_dim

        # ── Continue with remaining layers (Option B) ─────────────────────
        if self.insertion_layer == 'layer4':
            # p2_out: B×512 — goes directly to classifier (same as before)
            feature = p2_out
        elif self.insertion_layer == 'layer3':
            # reshape → layer4 → pool → 512
            x_cont = p2_out.view(insert_out.size(0),
                                 self._insert_C, self._insert_H, self._insert_W)
            out_4 = self.layer4(x_cont)
            feature = avg_pool2d(out_4, out_4.shape[2]).view(out_4.size(0), -1)
        elif self.insertion_layer == 'layer2':
            # reshape → layer3 → layer4 → pool → 512
            x_cont = p2_out.view(insert_out.size(0),
                                 self._insert_C, self._insert_H, self._insert_W)
            out_3  = self.layer3(x_cont)
            out_4  = self.layer4(out_3)
            feature = avg_pool2d(out_4, out_4.shape[2]).view(out_4.size(0), -1)

        if returnt == 'features':
            return feature

        out = self.classifier(feature)

        if returnt == 'out':
            return out
        elif returnt == 'all':
            return (out, feature)
        elif returnt == 'full':
            # out_3 / out_4 may be post-LM for layer2/layer3 insertion — noted
            _out_3 = out_3 if 'out_3' in dir() else None
            _out_4 = out_4 if 'out_4' in dir() else None
            return out, [
                out_0 if not self.return_prerelu else out_0_t,
                out_1 if not self.return_prerelu else self.layer1[-1].prerelu,
                out_2 if not self.return_prerelu else self.layer2[-1].prerelu,
                _out_3,
                _out_4,
            ]

        raise NotImplementedError(
            "Unknown return type. Must be in ['out', 'features', 'all', 'full'] "
            "but got {}".format(returnt))


def resnet18mamllm(nclasses: int, nf: int = 64, llm_block='sent_transf', llm_pretrain='True', insertion_layer='layer4') -> ResNetMamLLM:
    """
    Instantiates a ResNet18 network.

    Args:
        nclasses: number of output classes
        nf: number of filters

    Returns:
        ResNet network
    """
    return ResNetMamLLM(BasicBlock, [2, 2, 2, 2], nclasses, nf, llm_block, llm_pretrain, insertion_layer)


def resnet34mamllm(nclasses: int, nf: int = 64) -> ResNetMamLLM:
    """
    Instantiates a ResNet34 network.

    Args:
        nclasses: number of output classes
        nf: number of filters

    Returns:
        ResNet network
    """
    return ResNetMamLLM(BasicBlock, [3, 4, 6, 3], nclasses, nf)

def resnet50mamllm(nclasses: int, nf: int=64, llm_block='sent_transf'):
    return ResNetMamLLM(Bottleneck, [3,4,6,3], nclasses, nf, llm_block)


# if __name__ == '__main__':
#
# model = resnet18mamllm(nclasses=20)
#
# for name, _ in model.named_parameters():
#     print(name)


