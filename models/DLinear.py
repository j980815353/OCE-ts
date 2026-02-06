import torch
import torch.nn as nn
from layers.Autoformer_EncDec import series_decomp
from loss.hl_gauss import HLGaussLossFromSupport

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in
        self.sigma = configs.sigma

        kernel_size = 25
        self.decompsition = series_decomp(kernel_size)

        self.num_bins = configs.num_bins
        support = torch.linspace(-1,1, self.num_bins +1 )
        self.prob_transformer = HLGaussLossFromSupport(support, sigma=self.sigma)

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len, self.pred_len * self.num_bins))
                self.Linear_Trend.append(nn.Linear(self.seq_len, self.pred_len * self.num_bins))
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len * self.num_bins)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len * self.num_bins)

    def forward(self, x):
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init, trend_init = seasonal_init.permute(0, 2, 1), trend_init.permute(0, 2, 1)
        B, C, _ = seasonal_init.shape
        if self.individual:
            seasonal_output = torch.zeros([B, C, self.pred_len * self.num_bins], dtype=seasonal_init.dtype).to(x.device)
            trend_output = torch.zeros([B, C, self.pred_len * self.num_bins], dtype=trend_init.dtype).to(x.device)
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)  # [B, C, pred_len * num_bins]
            trend_output = self.Linear_Trend(trend_init)
        x = seasonal_output + trend_output  # [B, C, pred_len * num_bins]
        x = x.view(B, C, self.pred_len, self.num_bins).permute(0, 2, 1, 3)
        prob = x.softmax(dim=-1)
        return prob























