import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from accelerate import Accelerator
from peft import PeftModel

from .manager import get_manager
from ..model_mapping import hidden_layers_map


def get_hidden_layers(model):
    model_type = model.config.model_type
    attr_path = hidden_layers_map.get(model_type)
    if attr_path is None:
        raise ValueError(f"Unknown model_type {model_type}")
    # For a peft model, we need to take out the original model
    if isinstance(model, PeftModel):
        model = model.base_model
    layers = model.base_model
    for name in attr_path.split("."):
        layers = getattr(layers, name)
    return layers

def set_hidden_layers(model, new_hidden_layers):
    model_type = model.config.model_type
    attr_path = hidden_layers_map.get(model_type)
    if attr_path is None:
        raise ValueError(f"Unknown model_type {model_type}")
    # For a peft model, we need to take out the original model
    if isinstance(model, PeftModel):
        model = model.base_model
    parent = model.base_model
    names = attr_path.split(".")
    for name in names[:-1]:
        parent = getattr(parent, name)
    setattr(parent, names[-1], new_hidden_layers)


class CteExtractor:
    """
    Contextualized token embedding (named from InvBert).
    """
    def __init__(self, model):
        """

        :param model: A base model.
        """
        self.model = model
        self.target_layer = None
        self.accelerator = get_manager()

    def hook_encoder(self, target_layer, keep_n_layers=-1):
        """
        :param target_layer: Could be -1 for word embedding, or an integer >= 0
            for a hidden state layer. Note that 0 stands for the states after
            input embeddings, before any transformer layer. This is in
            accordance with ``hidden_states`` in model outputs.
        :param keep_n_layers: Number of transformer layers to keep in the model.
            Default -1 means keep all layers (only the target_layer is used for
            CTE extraction, but all layers remain in the model for unhook).
            Set to 0 to remove all layers (no forward possible, but useful for
            memory saving after weights are extracted).  Values > 0 keep that
            many layers and discard the rest.
        """
        self.target_layer = target_layer
        if self.target_layer >= 0:
            import gc
            orig_layers = get_hidden_layers(self.model)
            n_keep = len(orig_layers) if keep_n_layers < 0 else keep_n_layers
            assert n_keep >= self.target_layer, \
                f"keep_n_layers ({n_keep}) must be >= target_layer ({self.target_layer})"
            set_hidden_layers(self.model, orig_layers[:n_keep])
            if keep_n_layers >= 0:
                del orig_layers
                gc.collect()
                torch.cuda.empty_cache()

    def unhook_encoder(self):
        self.target_layer = None
    
    @torch.no_grad
    def forward(self, batch, output_attentions=False):
        """
        Consider `hook_encoder` first before calling this method.

        :param output_attentions: If True, also return attention weights from
            the model forward pass.  Requires attn_implementation='eager'.
        """
        if self.target_layer is None:
            raise RuntimeError("Hook encoder with target layer before calling forward.")
        device = self.model.device
        new_batch = {key:value.to(device) for key,value in batch.items() if isinstance(value, torch.Tensor)}
        if self.target_layer == -1:
            if 'input_ids' in new_batch:
                target_hidden_states = self.model.get_input_embeddings()(new_batch['input_ids'])
            elif 'inputs_embeds' in new_batch:
                target_hidden_states = new_batch['inputs_embeds']
        else:
            if 'input_ids' in new_batch:
                outputs = self.model(input_ids=new_batch['input_ids'], attention_mask=new_batch['attention_mask'],
                                     output_hidden_states=True, output_attentions=output_attentions,
                                     use_cache=False)
            else:
                outputs = self.model(inputs_embeds=new_batch['inputs_embeds'], attention_mask=new_batch['attention_mask'],
                                     output_hidden_states=True, output_attentions=output_attentions,
                                     use_cache=False)
            target_hidden_states = outputs.hidden_states[self.target_layer]
        # input_ids = new_batch['input_ids']
        # attention_mask = new_batch['attention_mask']
        # new_batch = {'hidden_states': target_hidden_states, 'input_ids': input_ids, 'attention_mask': attention_mask}
        new_batch['hidden_states'] = target_hidden_states
        for k, v in batch.items():
            if k not in new_batch:
                new_batch[k] = v
        
        # The last layer that actually ran (target_layer - 1) may store
        # original (pre-obfuscation) hidden states via _orig_hidden.
        layers = get_hidden_layers(self.model)
        last_run_layer = layers[self.target_layer - 1] if self.target_layer >= 1 else None
        if last_run_layer is not None and hasattr(last_run_layer, '_orig_hidden'):
            new_batch['original_hidden_states'] = last_run_layer._orig_hidden
        else:
            # Otherwise the states are assumed to be clean
            new_batch['original_hidden_states'] = new_batch['hidden_states']

        if output_attentions and self.target_layer >= 0 and hasattr(outputs, 'attentions') and len(outputs.attentions) > 0:
            new_batch['attentions'] = outputs.attentions[self.target_layer]  # [B, H, L, L]

        return new_batch
    
    def transform(self, dataloader, target_layer):
        """
        Transform samples of token ids to samples of contexual token embeddings.

        :param dataloader: A batch dataloader, where each batch has 3 fields
        """
        pro_bar = tqdm(range(len(dataloader)))
        pro_bar.set_description("Extracting contexual token embedding")
        # This will set `module.training=False` for all sub modules, which is crucial for getting correct and stable inference results.
        self.model.eval()
        new_batches = []
        self.hook_encoder(target_layer)
        for batch in dataloader:
            new_batch = self.forward(batch)
            # Locate back to cpu to avoid occupying the gpu memory for the whole dataset, and let the accelerator 
            # decide the data partition and transfer.
            new_batch = {key:value.to('cpu') for key,value in new_batch.items()}
            new_batches.append(new_batch)
            pro_bar.update(1)
        self.unhook_encoder()
        # Each batch's hidden_states have a shape of [B, L, H], where L is the padded dimension for the batch and might be different for every batch.
        # So we can no longer work in the sample-level, each batch has to be processed as an atomic unit.
        loader = DataLoader(new_batches, batch_size=None, shuffle=False, num_workers=0)
        return self.accelerator.prepare(loader)
    
    def generate_average_token_embeddings(self, dataloader, target_layer):
        """
        :return token_embeddings: A tensor of shape [V, H], where V is the number of valid tokens, H is the embedding size
        :return valid_token_ids: A length-V list of valid token ids
        """
        self.model.eval()

        dataloader = self.transform(dataloader, target_layer)
        
        hidden_size = self.model.config.hidden_size
        device = self.model.device
        
        candidate_embedding = torch.zeros(self.model.config.vocab_size, hidden_size, device=device)
        token_cnt = torch.zeros(self.model.config.vocab_size, device=device)
        pro_bar = tqdm(range(len(dataloader)), disable=not self.accelerator.is_main_process)
        pro_bar.set_description('Generating average token embedding')
        for batch in dataloader:
            with torch.no_grad():
                input_ids = batch['input_ids']
                target_hidden_states = batch["hidden_states"]
                attention_mask = batch['attention_mask'] 

                valid_ids = (attention_mask!=0)
                
                input_ids = input_ids[valid_ids]    # [Bv]
                target_hidden_states = target_hidden_states[valid_ids]  # [Bv, H], H for hidden size
                
                candidate_embedding.scatter_add_(0, input_ids.unsqueeze(1).repeat(1, hidden_size), target_hidden_states)
                token_cnt.scatter_add_(0, input_ids, torch.ones(input_ids.shape).type_as(token_cnt))
                
            pro_bar.update(1)
        
        candidate_embedding = self.accelerator.reduce(candidate_embedding, reduction='sum')
        token_cnt = self.accelerator.reduce(token_cnt, reduction='sum')
         
        valid_token_embeddings_ids = token_cnt.nonzero().squeeze()
        token_embeddings = candidate_embedding[valid_token_embeddings_ids]
        token_embeddings = (token_embeddings/token_cnt[valid_token_embeddings_ids].unsqueeze(1)).cpu()
        valid_token_ids = valid_token_embeddings_ids.cpu().tolist()
        
        return token_embeddings, valid_token_ids