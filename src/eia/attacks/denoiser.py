import torch
import torch.nn as nn
from functools import partial


class PCAEncoder(nn.Module):
    def __init__(self, P, mu):
        super().__init__()
        self.register_buffer("P", P)
        self.register_buffer("mu", mu)

    def forward(self, x):
        self.mu = self.mu.to(x.device)
        self.P = self.P.to(x.device)

        x_c = x - self.mu
        return x_c @ self.P
    
class PCADecoder(nn.Module):
    def __init__(self, k, H):
        super().__init__()
        self.linear = nn.Linear(k, H)
        # self.proj = nn.Sequential(
        #     nn.ReLU(),
        #     nn.Linear(H, H)
        # )

    def forward(self, z):
        # return self.proj(self.linear(z))
        return self.linear(z)

class PCADenoiser(nn.Module):
    def __init__(self, H, K=512):
        super().__init__()
        self.H = H
        self.K = K
        self.sum_x = torch.zeros(H, dtype=torch.float64)
        self.sum_xxT = torch.zeros(H, H, dtype=torch.float64)
        self.N = 0
        self.W = None
        self.mu = None
        self.c = None
        self.ln = nn.LayerNorm(H)
        # self.model = nn.Linear(H, H, bias=True)
        self.encoder = PCAEncoder(torch.zeros(H, K, dtype=torch.float32), torch.zeros(H, dtype=torch.float32))
        self.decoder = PCADecoder(K, H)

    def add_batch(self, embs):
        self.sum_x = self.sum_x.to(embs.device)
        self.sum_xxT = self.sum_xxT.to(embs.device)

        embs = embs.view(-1, embs.shape[-1])
        with torch.no_grad():
            self.N += embs.size(0)
            self.sum_x += embs.sum(dim=0)
            self.sum_xxT += embs.T @ embs
        
    def finalize(self):
        self.mu = self.sum_x / self.N
        self.c = self.sum_xxT / self.N - self.mu.unsqueeze(1) @ self.mu.unsqueeze(0)

        self.mu = self.mu.float()
        self.c = self.c.float()

        eigvals, eigvecs = torch.linalg.eigh(self.c)
        idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[idx]

        K = self.K
        print("PCA reduction dimensions: ", K)

        eigvecs = eigvecs[:, idx]

        P = eigvecs[:, :K]
        self.W = P @ P.T

        with torch.no_grad():
            self.encoder = PCAEncoder(P, self.mu)
            self.decoder.linear.weight.copy_(P)
            self.decoder.linear.bias.copy_(self.mu)

    def forward(self, noisy, clean=None):        
        noisy = noisy.to(next(self.parameters()).device)

        shape = noisy.shape
        noisy = noisy.view(-1, noisy.shape[-1])

        proj_noisy = self.decoder(self.encoder(noisy))
        norm_noisy = self.ln(proj_noisy).reshape(shape)
        if clean is not None:
            loss = torch.tensor(0)
            return {'prediction': norm_noisy,
                    'loss': loss}
        else:
            return {'prediction': norm_noisy}
    
    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        
class MLPDenoiser(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(H, H),
            nn.ReLU(),
            nn.Linear(H, H//2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(H//2, H),
            nn.ReLU(),
            nn.Linear(H, H),
        )

        self.ln_clean = nn.LayerNorm(H, elementwise_affine=False)
        self.ln_pred = nn.LayerNorm(H)
        self.loss = nn.MSELoss()
    
    def forward(self, noisy, clean=None):
        shape = noisy.shape
        pred_clean = self.decoder(self.encoder(noisy))
        pred_norm_clean = self.ln_pred(pred_clean).reshape(shape)
        if clean is not None:
            norm_clean = self.ln_clean(clean)
            loss = self.loss(pred_norm_clean, norm_clean)
            return {'prediction': pred_norm_clean,
                    'loss': loss}
        else:
            return {'prediction': pred_norm_clean}
        
    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

class TransformerDenoiser(nn.Module):
    def __init__(self, H):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=8,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=8,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=1)

        self.ln_clean = nn.LayerNorm(H, elementwise_affine=False)
        self.ln_pred = nn.LayerNorm(H)
        self.loss = nn.MSELoss()
    
    def forward(self, noisy, clean=None):
        shape = noisy.shape
        pred_clean = self.decoder(self.encoder(noisy))
        pred_norm_clean = self.ln_pred(pred_clean).reshape(shape)
        if clean is not None:
            norm_clean = self.ln_clean(clean)
            loss = self.loss(pred_norm_clean, norm_clean)
            return {'prediction': pred_norm_clean,
                    'loss': loss}
        else:
            return {'prediction': pred_norm_clean}
        
    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False


DENOISER_REGISTRY = {
    "pca": PCADenoiser,
    "transformer": TransformerDenoiser,
}

Denoiser = None

def set_denoiser_type(name):
    global Denoiser
    if name is None:
        Denoiser = None
    elif name.startswith('pca'):
        K = int(name.split('pca')[1])
        Denoiser = partial(DENOISER_REGISTRY['pca'], K=K)
    else:
        Denoiser = DENOISER_REGISTRY[name]

def get_denoiser_cls():
    return Denoiser