"""EEGIFNet (Cui et al., IEEE TIM 2024): dual-branch interactive fusion network.

Port of the official PyTorch code, https://github.com/Heng-Cui/EEGIFNet (EEGIFNet.py),
with unchanged layers. Two variants exist in the official code:
    OA_INet + OA_MNet : ocular-artifact variant (stride-1 convolutions, interaction blocks)
    MA_INet + MA_MNet : muscle-artifact variant (stride-2 convolutions, no interaction blocks)
The interaction network (INet) predicts the clean EEG and the artifact; the fusion network
(MNet) mixes the EEG estimate with (noisy - artifact estimate) by a learned sigmoid mask.
Unused layers of the official code are kept so that the parameter count matches the paper.
"""

import torch
import torch.nn as nn


def weights_init(module):
    if isinstance(module, nn.Conv1d):
        torch.nn.init.kaiming_uniform_(module.weight, mode="fan_in")
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


class Conv_Block(nn.Module):
    def __init__(self, channel=64, kernel=9, stride=1, padding=4):
        super().__init__()
        self.lay = nn.Sequential(
            nn.Conv1d(channel, channel // 2, kernel, stride, padding, bias=False),
            nn.BatchNorm1d(channel // 2),
            nn.Dropout(0.1),
            nn.Sigmoid(),
        )
        self.lay2 = nn.Sequential(
            nn.Conv1d(channel, channel, kernel, stride, padding),
            nn.BatchNorm1d(channel),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(channel, channel, kernel, stride, padding),
            nn.BatchNorm1d(channel),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(channel, channel // 2, kernel, stride, padding),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.lay2(x)


class Interaction_Block(nn.Module):
    def __init__(self, channel=64, outchannel=8):
        super().__init__()
        self.Conv_n2s = Conv_Block(channel * 2)
        self.Conv_s2n = Conv_Block(channel * 2)
        self.lay_s = nn.Sequential(
            nn.Conv1d(in_channels=channel, out_channels=outchannel, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(outchannel),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.lay_n = nn.Sequential(
            nn.Conv1d(in_channels=channel, out_channels=outchannel, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(outchannel),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, eeg_features, artifact_features):
        concatenated_features = torch.cat((artifact_features, eeg_features), dim=1)
        artifact_mask = self.Conv_n2s(concatenated_features)
        eeg_mask = self.Conv_s2n(concatenated_features)
        artifact_to_eeg = self.lay_s(artifact_features * artifact_mask)
        eeg_to_artifact = self.lay_n(eeg_features * eeg_mask)
        new_eeg_features = torch.cat((eeg_features, artifact_to_eeg), dim=1)
        new_artifact_features = torch.cat((artifact_features, eeg_to_artifact), dim=1)
        return new_eeg_features, new_artifact_features


class FusionNet(nn.Module):
    """OA_MNet and MA_MNet of the official code (identical layers)."""

    def __init__(self, signal_length=512):
        super().__init__()
        self.lay1 = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=32, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(in_channels=32, out_channels=1, kernel_size=9, stride=1, padding=4),
            nn.Sigmoid(),
        )
        self.fc = nn.Linear(32 * signal_length, signal_length)  # unused in the official forward pass

    def forward(self, noisy, eeg_estimate, artifact_estimate):
        # noisy [B,1,T], eeg_estimate [B,T], artifact_estimate [B,T]
        eeg_from_eeg_branch = eeg_estimate.unsqueeze(1)
        eeg_from_artifact_branch = noisy - artifact_estimate.unsqueeze(1)
        mask = self.lay1(torch.cat((noisy, eeg_from_eeg_branch, eeg_from_artifact_branch), dim=1))
        fused_eeg = eeg_from_eeg_branch * mask + eeg_from_artifact_branch * (1 - mask)
        return fused_eeg


class OA_INet(nn.Module):
    def __init__(self, signal_length=512):
        super().__init__()
        self.c1_e = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm1_e = nn.BatchNorm1d(num_features=32)
        self.relu1_e = nn.ReLU()
        self.drop1_e = nn.Dropout(p=0.1)
        self.drop = nn.Dropout(p=0.1)

        self.c1_n = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm1_n = nn.BatchNorm1d(num_features=32)
        self.relu1_n = nn.ReLU()
        self.drop1_n = nn.Dropout(p=0.1)
        self.i1 = Interaction_Block(32)

        self.c2_e = nn.Conv1d(in_channels=32 + 8, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm2_e = nn.BatchNorm1d(num_features=32)
        self.relu2_e = nn.ReLU()
        self.c2_n = nn.Conv1d(in_channels=32 + 8, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm2_n = nn.BatchNorm1d(num_features=32)
        self.relu2_n = nn.ReLU()
        self.i2 = Interaction_Block(32)

        self.c3_e = nn.Conv1d(in_channels=32 + 8, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm3_e = nn.BatchNorm1d(num_features=32)
        self.relu3_e = nn.ReLU()
        self.c3_n = nn.Conv1d(in_channels=32 + 8, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.batnorm3_n = nn.BatchNorm1d(num_features=32)
        self.relu3_n = nn.ReLU()
        self.i3 = Interaction_Block(32)

        self.rnn_e = nn.GRU(input_size=32 + 8, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.rnn_n = nn.GRU(input_size=32 + 8, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.i4 = Interaction_Block(64)  # unused in the official forward pass

        self.f1_e = nn.Linear(64 * signal_length, 512)
        self.f1_n = nn.Linear(64 * signal_length, 512)
        self.fc1 = nn.Linear(512 * 2, 512)  # unused in the official forward pass
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)
        self.fc2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=0.1)
        self.fc3 = nn.Linear(512, 512)
        self.fc4 = nn.Linear(512, signal_length)
        self.fc5 = nn.Linear(512, signal_length)

    def forward(self, x):
        e = self.drop1_e(self.relu1_e(self.batnorm1_e(self.c1_e(x))))
        n = self.drop1_n(self.relu1_n(self.batnorm1_n(self.c1_n(x))))
        e, n = self.i1(e, n)

        e = self.drop1_e(self.relu2_e(self.batnorm2_e(self.c2_e(e))))
        n = self.drop1_n(self.relu2_n(self.batnorm2_n(self.c2_n(n))))
        e, n = self.i2(e, n)

        e = self.drop1_e(self.relu3_e(self.batnorm3_e(self.c3_e(e))))
        n = self.drop1_n(self.relu3_n(self.batnorm3_n(self.c3_n(n))))
        e, n = self.i3(e, n)

        e, _ = self.rnn_e(e.permute(0, 2, 1))
        n, _ = self.rnn_n(n.permute(0, 2, 1))
        e = self.drop(e.reshape(e.size(0), -1))
        n = self.drop(n.reshape(n.size(0), -1))

        e_out = self.drop(self.relu1(self.f1_e(e)))
        n_out = self.drop(self.relu1(self.f1_n(n)))
        e_out = self.drop(self.relu1(self.fc2(e_out)))
        n_out = self.drop(self.relu1(self.fc3(n_out)))
        e_out = self.fc4(e_out)
        n_out = self.fc5(n_out)
        return e_out, n_out


class MA_INet(nn.Module):
    def __init__(self, signal_length=512):
        super().__init__()
        self.c1_e = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm1_e = nn.BatchNorm1d(num_features=32)
        self.relu1_e = nn.ReLU()
        self.drop1_e = nn.Dropout(p=0.1)
        self.drop = nn.Dropout(p=0.1)

        self.c1_n = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm1_n = nn.BatchNorm1d(num_features=32)
        self.relu1_n = nn.ReLU()
        self.drop1_n = nn.Dropout(p=0.1)
        self.i1 = Interaction_Block(32)  # unused in the official forward pass

        self.c2_e = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm2_e = nn.BatchNorm1d(num_features=32)
        self.relu2_e = nn.ReLU()
        self.c2_n = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm2_n = nn.BatchNorm1d(num_features=32)
        self.relu2_n = nn.ReLU()
        self.i2 = Interaction_Block(32)  # unused in the official forward pass

        self.c3_e = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm3_e = nn.BatchNorm1d(num_features=32)
        self.relu3_e = nn.ReLU()
        self.c3_n = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.batnorm3_n = nn.BatchNorm1d(num_features=32)
        self.relu3_n = nn.ReLU()
        self.i3 = Interaction_Block(32)  # unused in the official forward pass

        self.rnn_e = nn.GRU(input_size=32, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.rnn_n = nn.GRU(input_size=32, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.i4 = Interaction_Block(64)  # unused in the official forward pass

        downsampled_length = signal_length // 8
        self.f1_e = nn.Linear(64 * downsampled_length, 512)
        self.f1_n = nn.Linear(64 * downsampled_length, signal_length)
        self.fc1 = nn.Linear(512 * 2, 512)  # unused in the official forward pass
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)
        self.fc2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=0.1)
        self.fc3 = nn.Linear(512, 512)  # unused in the official forward pass
        self.fc4 = nn.Linear(512, signal_length)
        self.fc5 = nn.Linear(512, 512)  # unused in the official forward pass

    def forward(self, x):
        e = self.drop1_e(self.relu1_e(self.batnorm1_e(self.c1_e(x))))
        n = self.drop1_n(self.relu1_n(self.batnorm1_n(self.c1_n(x))))
        e = self.drop1_e(self.relu2_e(self.batnorm2_e(self.c2_e(e))))
        n = self.drop1_n(self.relu2_n(self.batnorm2_n(self.c2_n(n))))
        e = self.drop1_e(self.relu3_e(self.batnorm3_e(self.c3_e(e))))
        n = self.drop1_n(self.relu3_n(self.batnorm3_n(self.c3_n(n))))

        e, _ = self.rnn_e(e.permute(0, 2, 1))
        n, _ = self.rnn_n(n.permute(0, 2, 1))
        e = self.drop(e.reshape(e.size(0), -1))
        n = self.drop(n.reshape(n.size(0), -1))

        e_out = self.drop(self.relu1(self.f1_e(e)))
        n_out = self.f1_n(n)
        e_out = self.drop(self.relu1(self.fc2(e_out)))
        e_out = self.fc4(e_out)
        return e_out, n_out


class EEGIFNet(nn.Module):
    """INet + fusion net. variant: 'ocular' (OA_INet) or 'muscle' (MA_INet)."""

    def __init__(self, variant="ocular", signal_length=512):
        super().__init__()
        if variant == "ocular":
            self.interaction_net = OA_INet(signal_length)
        elif variant == "muscle":
            self.interaction_net = MA_INet(signal_length)
        else:
            raise ValueError(f"Unknown EEGIFNet variant: {variant}")
        self.fusion_net = FusionNet(signal_length)
        self.apply(weights_init)

    def forward(self, noisy):
        # noisy [B,1,T] -> fused EEG [B,1,T], branch EEG [B,1,T], branch artifact [B,1,T]
        branch_eeg, branch_artifact = self.interaction_net(noisy)
        fused_eeg = self.fusion_net(noisy, branch_eeg, branch_artifact)
        return {
            "y_hat": fused_eeg,
            "branch_eeg": branch_eeg.unsqueeze(1),
            "branch_artifact": branch_artifact.unsqueeze(1),
        }
