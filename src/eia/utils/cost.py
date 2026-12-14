import torch
import torch.nn.functional as F

class CostMatrix:
    def __call__(self, A: torch.Tensor, B: torch.Tensor):
        pass

class L2CostMatrix(CostMatrix):
    def __call__(self, A: torch.Tensor, B: torch.Tensor):
        cost_matrix = torch.cdist(A, B, p=2)
        return cost_matrix
    

class EdnnCostMatrix(CostMatrix):
    def __call__(self, A, B):
        A_shifted = torch.cat([A[:, 1:], A[:, 0:1]], dim=1)
        B_shifted = torch.cat([B[:, 1:], B[:, 0:1]], dim=1)
        A_diff = A - A_shifted
        B_diff = B - B_shifted
        
        return L2CostMatrix()(A_diff, B_diff)
    
class CosineCostMatrix(CostMatrix):
    def __call__(self, A: torch.Tensor, B: torch.Tensor):
        A_norm = F.normalize(A, p=2, dim=1)
        B_norm = F.normalize(B, p=2, dim=1)
    
        sim_matrix = (torch.mm(A_norm, B_norm.transpose(0, 1)) + 1) / 2
        return 1 - sim_matrix
