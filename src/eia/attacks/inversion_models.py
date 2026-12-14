import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoModel, AutoConfig
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig
import os
import importlib
import math

from ..utils import freeze, freeze_before_layer, IGNORE_ID
from ..model_mapping import inversion_model_map, model_lookup
from .denoiser import get_denoiser_cls


"""
List of possible inversion models used in the InvBERT attack.
Reference: https://github.com/xzhou20/TextObfuscator/blob/main/models/attack_models.py
"""


def _save_input_proj(input_proj: nn.Module, path: str):
    """Save an input_proj module."""
    torch.save({'state_dict': input_proj.state_dict()}, path)


def _load_input_proj(path: str) -> nn.Module:
    """Load a saved input_proj, which is a plain ``nn.Linear``."""
    save_obj = torch.load(path, map_location="cpu")
    state = save_obj if 'state_dict' not in save_obj else save_obj['state_dict']
    proj = nn.Linear(state['weight'].shape[1], state['weight'].shape[0])
    proj.load_state_dict(state)
    return proj


class InversionMLP(nn.Module):
    """
    Based on a simple multi-layer perceptron. This is used in the original InvBERT paper.
    """
    def __init__(self, config):
        super(InversionMLP,self).__init__()

        self.vocab_size = config.vocab_size
        self.input_size = config.hidden_size
        hidden_size=2048
        
        self.model = nn.Sequential(nn.Linear(self.input_size, hidden_size), 
                                nn.ReLU(), 
                                nn.Linear(hidden_size, self.vocab_size))

        self.loss = torch.nn.CrossEntropyLoss()


    def forward(self, x, labels=None, attention_mask=None, token_type_ids=None):
        if attention_mask!=None:
            x *= attention_mask[:,:,None].repeat(1,1,x.shape[-1])
        logits = self.model(x)

        loss = None
        if labels is not None:
            bsz, seq_len, hid_dim = x.shape
            device = x.device
            active_loss  = attention_mask.view(-1) == 1
            active_labels = torch.where(
                    active_loss, labels.view(-1), torch.tensor(self.loss.ignore_index).type_as(labels)
                )
            active_logits = logits.view(-1, self.vocab_size)
            loss = self.loss(active_logits, active_labels)
        return logits, loss

    def predict(self, x, labels=None, attention_mask=None, token_type_ids=None):
        if attention_mask!=None:
            x *= attention_mask[:,:,None].repeat(1,1,x.shape[-1])
            # x *= attention_mask[:,None, :,None].repeat(1,2,1,x.shape[-1])
        logits = self.model(x)
        # logits = self.top_classifier(logits)
        pred = torch.argmax(F.softmax(logits,dim=-1), dim=2)
        return logits, pred
    

class InversionLM(nn.Module):
    @classmethod
    def get_concrete_model(cls, model_name):
        """
        Get the concrete inversion model class based on model name.

        :param model_name: Model name (e.g., 'llama3-8b', 'qwen2.5-7b')
        :return: Concrete inversion model class
        """
        module = importlib.import_module(f'{__package__}.inversion_models')
        cls_name = inversion_model_map[model_name]
        cls_ = getattr(module, cls_name)
        return cls_


class InversionMaskedLM(InversionLM):
    """
    Based on a pretrained masked language model.

    When the defense expands the hidden dimension (d -> d'),
    pass ``input_dim=d'`` to ``from_pretrained`` so that a learnable linear
    projection ``[d', d]`` is prepended before the transformer.
    """
    def __init__(self):
        super().__init__()
        self.model = None
        self.denoiser = None
        self.input_proj = None  # optional projection for dim mismatch

    @classmethod
    def from_pretrained(cls, model_name_or_path, input_dim=None):
        res = InversionMaskedLM()
        Denoiser = get_denoiser_cls()
        if os.path.isdir(model_name_or_path):
            res.model = AutoModelForMaskedLM.from_pretrained(model_name_or_path, device_map='auto')
            if Denoiser is not None:
                res.denoiser = Denoiser(res.model.config.hidden_size).to('cuda:0')
                denoiser_state_dict = torch.load(os.path.join(model_name_or_path, "denoiser.pt"), map_location="cuda:0")
                res.denoiser.load_state_dict(denoiser_state_dict)
            # Load input projection if it was saved
            proj_path = os.path.join(model_name_or_path, "input_proj.pt")
            if os.path.exists(proj_path):
                res.input_proj = _load_input_proj(proj_path).to('cuda:0')
        else:
            res.model = AutoModelForMaskedLM.from_pretrained(model_lookup[model_name_or_path], device_map='auto')
            if Denoiser is not None:
                res.denoiser = Denoiser(res.model.config.hidden_size).to('cuda:0')

        # Create input projection if input_dim differs from model hidden size
        d_model = res.model.config.hidden_size
        if input_dim is not None and input_dim != d_model and res.input_proj is None:
            res.input_proj = nn.Linear(input_dim, d_model).to('cuda:0')

        return res
    
    def freeze(self):
        freeze(self.model)

    def freeze_before_layer(self, layer_idx):
        freeze_before_layer(self.model.base_model, layer_idx)
    
    def freeze_word_embeddings(self):
        for p in self.model.get_input_embeddings().parameters():
            p.requires_grad = False
    
    def save_pretrained(self, out_dir, *args, **kwargs):
        self.model.save_pretrained(out_dir, *args, **kwargs)
        if self.denoiser is not None:
            torch.save(self.denoiser.state_dict(), os.path.join(out_dir, 'denoiser.pt'))
        if self.input_proj is not None:
            _save_input_proj(self.input_proj, os.path.join(out_dir, 'input_proj.pt'))

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, x, label=None, attention_mask=None, denoise=False, clean=None, **kwargs):
        """
        :param x: Tensor of shape [B, L, input_size]
        """
        if denoise:
            denoised = self.denoiser.forward(x, clean=clean)
            x = denoised['prediction']

        if self.input_proj is not None:
            x = self.input_proj(x)

        outputs = self.model(inputs_embeds=x, labels=label, attention_mask=attention_mask, **kwargs)  # [chunk_size, L, vocab_size]

        if denoise and clean is not None:
            outputs.loss += denoised['loss']
        return outputs


class InversionCausalLM(InversionLM):
    """
    Based on a pretrained causal language model.

    When the defense expands the hidden dimension (d -> d'),
    pass ``input_dim=d'`` to ``from_pretrained`` so that a learnable linear
    projection ``[d', d]`` is prepended before the transformer.
    """
    def __init__(self):
        super().__init__()
        self.model = None
        self.denoiser = None
        self.input_proj = None  # optional projection for dim mismatch

    @classmethod
    def from_pretrained(cls, model_name_or_path, input_dim=None):
        res = InversionCausalLM()
        Denoiser = get_denoiser_cls()
        if os.path.isdir(model_name_or_path):
            res.lora_cfg = PeftConfig.from_pretrained(model_name_or_path)
            res.base = AutoModelForCausalLM.from_pretrained(
                res.lora_cfg.base_model_name_or_path,
                dtype=torch.bfloat16,
                device_map='auto'
            )
            res.model = PeftModel.from_pretrained(res.base, model_name_or_path)
            if Denoiser is not None:
                res.denoiser = Denoiser(res.model.config.hidden_size).to('cuda:0')
                denoiser_state_dict = torch.load(os.path.join(model_name_or_path, "denoiser.pt"), map_location="cuda:0")
                res.denoiser.load_state_dict(denoiser_state_dict)
            # Load input projection if it was saved
            proj_path = os.path.join(model_name_or_path, "input_proj.pt")
            if os.path.exists(proj_path):
                res.input_proj = _load_input_proj(proj_path).to(dtype=torch.bfloat16, device='cuda:0')
        else:
            res.base = AutoModelForCausalLM.from_pretrained(
                model_lookup[model_name_or_path],
                dtype=torch.bfloat16,
                # attn_implementation="flash_attention_2"  # [TODO] do we need this?
                device_map='auto'
            )
            res.lora_cfg = LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                bias='none',
                # target_modules=None,    # Let PEFT automatically decide
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                task_type='CAUSAL_LM'
            )
            res.model = get_peft_model(res.base, res.lora_cfg)
            if Denoiser is not None:
                res.denoiser = Denoiser(res.model.config.hidden_size).to('cuda:0')

        # Create input projection if input_dim differs from model hidden size
        d_model = res.model.config.hidden_size
        if input_dim is not None and input_dim != d_model and res.input_proj is None:
            res.input_proj = nn.Linear(input_dim, d_model).to(
                dtype=torch.bfloat16, device='cuda:0'
            )

        res.model.print_trainable_parameters()
        return res
    
    def freeze(self):
        freeze(self.model)

    def freeze_before_layer(self, layer_idx):
        freeze_before_layer(self.model.base_model, layer_idx)
    
    def freeze_word_embeddings(self):
        for p in self.model.get_input_embeddings().parameters():
            p.requires_grad = False
    
    def save_pretrained(self, out_dir, *args, **kwargs):
        self.model.save_pretrained(out_dir, *args, **kwargs)
        if self.denoiser is not None:
            torch.save(self.denoiser.state_dict(), os.path.join(out_dir, 'denoiser.pt'))
        if self.input_proj is not None:
            _save_input_proj(self.input_proj, os.path.join(out_dir, 'input_proj.pt'))

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, input_embeds, label=None, attention_mask=None, denoise=False, clean=None):
        """
        :param input_embeds: Tensor of shape [B, L, input_size].
        """
        if denoise:
            denoised = self.denoiser.forward(input_embeds, clean=clean)
            input_embeds = denoised['prediction']

        if self.input_proj is not None:
            input_embeds = self.input_proj(input_embeds.to(torch.bfloat16))

        # Don't give `labels` during forward, because causal LM has a one-step right shift for 
        # computing loss, which is not what we want: we want no shift
        outputs = self.model(inputs_embeds=input_embeds.to(torch.bfloat16), attention_mask=attention_mask,
                             use_cache=False, return_dict=True)
        logits = outputs.logits  # [B, L, vocab_size]
        if label is not None:
            outputs.loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                label.view(-1),
            )
            if denoise and clean is not None:
                outputs.loss += denoised['loss']
        return outputs
