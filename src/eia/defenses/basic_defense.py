import torch
from torch.nn import CrossEntropyLoss
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoModelForCausalLM, get_scheduler
from tqdm import tqdm
from dataclasses import dataclass
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig

from ..utils import IGNORE_ID
from ..utils.manager import get_manager
from ..data.glue import get_task_info
from ..utils.cte import CteExtractor
from ..utils import split_weight_decay_group, extended_special_tokens, ensure_special_tokens
from ..model_mapping import model_lookup


def randperm_with_fixed(n, fixed_idx=None, device=None):
    """
    :return perm: A random permutation with indices in `fixed_idx` fixed.
    """
    if fixed_idx is None:
        return torch.randperm(n, device=device)
    
    perm = torch.arange(n, device=device)

    fixed_idx = torch.as_tensor(fixed_idx, dtype=torch.int, device=device)
    mask = torch.ones(n, dtype=torch.bool, device=device)
    mask[fixed_idx] = False
    free_idx = torch.nonzero(mask, as_tuple=True)[0]

    perm[free_idx] = free_idx[torch.randperm(free_idx.numel(), device=device)]
    return perm

def auto_model_class(task_type: str):
    """The ``Auto*`` class a defense of this task type is loaded with.

    Anything that loads a checkpoint *outside* ``Defense.load()`` (e.g. an
    attack fetching the public embedding table) must use the same class.
    ``AutoModel`` is not a safe substitute: for some configs (Qwen3.5) it
    resolves to a wrapper whose parameter names differ from the checkpoint
    (``language_model.*`` vs ``model.*``), so every tensor lands in
    ``unexpected_keys``, nothing is loaded, and the caller silently works with
    randomly initialised weights.
    """
    if task_type == 'clf-sent':
        return AutoModelForSequenceClassification
    if task_type == 'clf-token':
        return AutoModelForTokenClassification
    return AutoModelForCausalLM


@dataclass
class BasicDefenseConfig:
    task: str
    learning_rate: float
    n_epochs: int
    batch_size: int
    max_length: int = 128
    compute_metric_every: int = 10


class Defense:
    def __init__(self, name: str):
        self.name = name
        self.manager = get_manager()
        self.config = None
    
    def set_task(self, task):
        self.task_info = get_task_info(task)
        return self

    def set_mode(self, mode: str):
        if mode == 'train':
            self.model.train()
        elif mode == 'eval':
            self.model.eval()
        else:
            raise ValueError(f"Unrecognized mode: {mode}")
        return self
    
    def set_defend_layer(self, layer: int | str, keep_n_layers=-1):
        self.cte_extractor.hook_encoder(layer, keep_n_layers=keep_n_layers)
        return self

    def _get_lora_config(self):
        """Return the LoRA config for this defense. Override to customize."""
        return LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            task_type='CAUSAL_LM'
        )

    def _post_peft_setup(self):
        """Called after PEFT model is created. Override to customize trainable params."""
        pass

    def unset_defend_layer(self):
        self.cte_extractor.unhook_encoder()
        return self
    
    def hook_model(self):
        return self
    
    def unhook_model(self):
        return self
    
    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        raise NotImplementedError("Dataset conversion not implemented")
    
    def configure(self, datasets):
        with self.manager.main_process_first():
            self.train_dataloader = self.convert_dataset_to_dataloader(datasets['train'], self.config.batch_size, self.task_info['type'], False, max_length=self.config.max_length)
            self.eval_dataloader = self.convert_dataset_to_dataloader(datasets['validation'], self.config.batch_size, self.task_info['type'], False, max_length=self.config.max_length)

        # first unwrap so that it also works if self.model has been prepared by Accelerator
        grouped_parameters = split_weight_decay_group(self.manager.unwrap_model(self.model)) 
        self.optimizer = torch.optim.AdamW(grouped_parameters, lr=self.config.learning_rate)

        scheduler_steps = len(self.train_dataloader) * self.config.n_epochs // self.manager.gradient_accumulation_steps
        self.lr_scheduler = get_scheduler(
            name='linear',
            optimizer=self.optimizer,
            num_warmup_steps=int(0.05*scheduler_steps),
            num_training_steps=scheduler_steps,
        )
 
        self.lr_scheduler, self.train_dataloader, self.eval_dataloader = \
            self.manager.prepare(self.lr_scheduler, self.train_dataloader, self.eval_dataloader)
        self.model, self.optimizer = self.manager.prepare(
            self.model, self.optimizer,
            device_placement=[False, False]
        )

        return self
    
    def forward(self, batch):
        if 'original_input_ids' in batch:
            batch.pop('original_input_ids')

        if self.model.config.model_type == 'bert':
            # Due to the bug described in `README.md`, we have to compute the loss manually to avoid device mismatch
            labels = None
            if 'labels' in batch:
                labels = batch.pop('labels')
            outputs = self.model(**batch)
            if labels is not None:
                batch['labels'] = labels

            # [TODO] Now we are only coding for single label classification. If other cases are needed, have to copy 
            # their processing from `modeling_bert.py`.
            # move labels to correct device to enable model parallelism
            labels = labels.to(outputs.logits.device)
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(outputs.logits.view(-1, self.model.num_labels), labels.view(-1))
            outputs.loss = loss

        else:
            outputs = self.model(**batch)
        
        return outputs
    
    def train_epoch(self, epoch_id=0):
        pro_bar = tqdm(range(len(self.train_dataloader)), disable=not self.manager.is_main_process)
        self.set_mode("train")
        total_loss = 0
        self.optimizer.zero_grad()
        for step, batch in enumerate(self.train_dataloader):
            # Wrapping with `accumulate` will automatically handle the magic of potential gradient accumulation for us.
            # `DataLoader` returned by accelerator.prepare internally stores a shared GradientState singleton which can
            # sync with the end of a dataloader, so we don't need to handle that.
            with self.manager.accumulate(self.model):
                outputs = self.forward(batch)
                
                loss = outputs.loss
                self.manager.backward(loss)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                total_loss += loss.detach().float()
                pro_bar.set_description(
                    '[loss:{:.4f}]'.format(total_loss/(step+1)))
                pro_bar.update(1)

                self.manager.log(
                    {
                        f"train/{self.name}-loss": total_loss/(step+1),
                    },
                    step=epoch_id * len(self.train_dataloader) + step,
                )

                if step % self.config.compute_metric_every == 0:
                    self.update_task_metric(batch, outputs)
                    metric = self.get_task_metric()
                    for k in list(metric.keys()):
                        v = metric.pop(k)
                        metric[f'train/{self.name}-' + k] = v
                    self.manager.log(metric, epoch_id * len(self.train_dataloader) + step)

    @torch.no_grad
    def defend(self, batch, output_attentions=False):
        """
        :param batch: Batch of sentences. Have fields `input_ids` and `attention_mask`, both of shape [N, L].
        :param output_attentions: If True, also return attention weights from the model.
            Requires attn_implementation='eager'.
        :return perturbed: Tensor of shape [N, L, H], N is # of sentences, L is sentence length,
            H is embedding size.
        :return original: Original (pre-obfuscation) hidden states, or None.
        :return attentions: Tuple of [B, H, L, L] per layer (only if output_attentions=True), or None.
        """
        outputs = self.cte_extractor.forward(batch, output_attentions=output_attentions)
        attentions = outputs.get('attentions')
        return outputs['hidden_states'], outputs.get('original_hidden_states'), attentions
    
    def update_task_metric(self, batch, outputs, gather_remain=None):
        """
        :return *: Number of samples that are added to metric computation.
        """
        predictions = outputs.logits.argmax(dim=-1)
        predictions, references = self.manager.gather((predictions, batch["labels"]))
        # If we are in a multiprocess environment, the last batch has duplicates.
        # `gather_remain` is an upper bound for remaining samples
        if gather_remain is not None:
            predictions = predictions[:gather_remain]
            references = references[:gather_remain]

        if self.task_info['type'] == 'clf-sent' or self.task_info['type'] == 'clf-token':
            self.task_info['metric'].add_batch(
                predictions=predictions,
                references=references,
            )
        elif self.task_info['type'] == 'gen':
            batch_size = predictions.size(0)
            pred_texts = []
            label_texts = []
            for i in range(batch_size):
                pred = predictions[i]
                label = references[i]
                valid_pos = (label != IGNORE_ID)
                if valid_pos.sum() == 0:
                    pred_texts.append('')
                    label_texts.append('')
                    continue
                pred_tokens = pred[valid_pos]
                label_tokens = label[valid_pos]
                pred_text = self.tokenizer.decode(pred_tokens, skip_special_tokens=True)
                label_text = self.tokenizer.decode(label_tokens, skip_special_tokens=True)
                pred_texts.append(pred_text)
                label_texts.append(label_text)
            self.task_info['metric'].add_batch(
                predictions=pred_texts,
                references=label_texts,
            )
        else:
            raise NotImplementedError(f"Unknown task type '{self.task_info['type']}'")

        return len(references)
    
    def get_task_metric(self):
        metric = self.task_info['metric'].compute()
        return metric
    
    def save_epoch(self, epoch_id, branch=None):
        self.manager.save_epoch(epoch_id, branch=branch)

    def load_epoch(self, epoch_id, branch=None):
        self.manager.load_epoch(epoch_id, branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None, attn_implementation=None):
        """
        :param model_name: A hugging face model name, or None. If None, load from a preconfigured
            directory in the global project manager.
        :param branch: Branch name for the project manager.
        :param use_lora: Whether to wrap the model with LoRA.
            - None (default): use the ``use_lora`` field from ``task_config`` in ``data/glue.py``.
            - True / False: override the task_config default.
        :param attn_implementation: Passed to ``from_pretrained`` (e.g. 'eager', 'sdpa').
        """
        # Resolve use_lora: explicit argument > task_config > fallback (True for gen)
        if use_lora is not None:
            self._use_lora = use_lora
        else:
            self._use_lora = self.task_info.get('use_lora', self.task_info['type'] == 'gen')

        # [TODO] Need to add a map from model to preferred dtype. Now I just let classification model uses float32, gen model uses bfloat16.
        # But the better practice is to let small model use float32, big model use bfloat16. I found that bfloat16 degrades the accuracy
        # of roberta-base model by a large scale, probably because the model is too small.
        # Sentence classification model
        task_type = self.task_info['type']
        if task_type not in ('clf-sent', 'clf-token', 'gen'):
            raise NotImplementedError(f"Unknown task type '{task_type}'")
        ModelClass = auto_model_class(task_type)
        if task_type == 'clf-token':
            dtype = torch.float32
            tok_kwargs = {
                'add_prefix_space': True  # This is necessary for token-level task with tokenizers like Roberta
            }
        elif task_type == 'clf-sent':
            dtype = torch.float32
            tok_kwargs = {}
        else:
            dtype = torch.bfloat16
            tok_kwargs = {}

        load_model = self.manager.load_peft_model if self._use_lora else self.manager.load_model

        from_pretrained_kwargs = {}
        if attn_implementation is not None:
            from_pretrained_kwargs['attn_implementation'] = attn_implementation

        if model_name is not None:
            self._native_tokenizer = AutoTokenizer.from_pretrained(model_lookup[model_name], **tok_kwargs)

            # [TODO] num_labels will not be saved in `config.json`, need to check whether future loading works.
            self.model = ModelClass.from_pretrained(
                model_lookup[model_name],
                dtype=dtype,
                device_map='auto',
                num_labels=self.task_info['num_labels'],
                **from_pretrained_kwargs,
            )
            ensure_special_tokens(self._native_tokenizer, self.model)
            if self._use_lora:
                lora_cfg = self._get_lora_config()
                self.model = get_peft_model(self.model, lora_cfg)
                self._post_peft_setup()
                self.model.print_trainable_parameters()
        else:
            self.model, self._native_tokenizer = load_model(
                ModelClass, AutoTokenizer, dtype=dtype, device_map='auto', branch=branch, **from_pretrained_kwargs)
            
        # [TODO] This will move model to a single gpu, costing lot of gpu memory, so we better not prepare here, and let the user
        # decide whether to prepare the model or not.
        # self.model = self.manager.prepare(self.model)
        self.cte_extractor = CteExtractor(self.model)
        self.filter_tokens = extended_special_tokens(self._native_tokenizer)

    @property
    def native_tokenizer(self):
        return self._native_tokenizer
    
    @property
    def tokenizer(self):
        raise NotImplementedError(".tokenizer property is not implemented")
    
    @torch.no_grad
    def shuffled_to_original(self, ids):
        """
        Convert input ids into original ids.
        The default implementation is to directly return the input ids.
        Overload this method in a subclass if different behavior is expected.
        """
        return ids
    
    @torch.no_grad
    def original_to_shuffled(self, ids):
        """
        Convert ids into shuffled ids.
        The default implementation is to directly return the ids.
        Overload this method in a subclass if different behavior is expected.
        """
        return ids

    @torch.no_grad
    def eval(self, dataloader, epoch_id=0):
        self.set_mode("eval")
        samples_seen = 0
        
        for step, batch in enumerate(dataloader):
            outputs = self.forward(batch)

            # [TODO] Need to check whether `len(dataloader.dataset)` is what we expect.
            cur_num = self.update_task_metric(batch, outputs, 
                                              gather_remain=len(dataloader.dataset) - samples_seen)
            samples_seen += cur_num
            
        eval_metric = self.get_task_metric()
        
        for k, v in eval_metric.items():
            self.manager.log(
                {
                    f"eval/{self.name}-{k}": v,
                },
                step=epoch_id,
            )
        return eval_metric
    
    @torch.no_grad()
    def get_attention_weights(self, layer_idx: int):
        """
        Extract obfuscated attention weights from a specific layer.
        
        This is used by attention intermediate attacks to manually
        compute attention output before o_proj.
        
        :param layer_idx: Layer index
        :return: dict with 'W_q', 'W_k', 'W_v', 'W_o' weights and metadata
        """
        from ..utils.cte import get_hidden_layers
        
        layers = get_hidden_layers(self.model)
        target_layer = layers[layer_idx]
        
        model_type = self.model.config.model_type
        
        # Get weight paths based on model type
        if model_type in ['llama', 'mistral', 'qwen2', 'qwen3_5']:
            # LLaMA-style models
            W_q = target_layer.self_attn.q_proj.weight.data.T  # [d', n_heads * d_head]
            W_k = target_layer.self_attn.k_proj.weight.data.T  # [d', n_kv_heads * d_head]
            W_v = target_layer.self_attn.v_proj.weight.data.T  # [d', n_kv_heads * d_head]
            W_o = target_layer.self_attn.o_proj.weight.data.T  # [n_heads * d_head, d']
            
            n_heads = self.model.config.num_attention_heads
            n_kv_heads = getattr(self.model.config, 'num_key_value_heads', n_heads)
            d_head = self.model.config.head_dim
        elif model_type == 'bert':
            # BERT has different naming
            W_q = target_layer.attention.self.query.weight.data.T
            W_k = target_layer.attention.self.key.weight.data.T
            W_v = target_layer.attention.self.value.weight.data.T
            W_o = target_layer.attention.output.dense.weight.data.T
            
            n_heads = self.model.config.num_attention_heads
            n_kv_heads = n_heads  # BERT uses MHA
            d_head = self.model.config.hidden_size // n_heads
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        return {
            'W_q': W_q,
            'W_k': W_k,
            'W_v': W_v,
            'W_o': W_o,
            'n_heads': n_heads,
            'n_kv_heads': n_kv_heads,
            'd_head': d_head,
        }
    
    @torch.no_grad()
    def get_rope_cache(self, seq_len: int = 512):
        """
        Get RoPE cos/sin cache if the model uses RoPE.
        
        Note: cos and sin have shape [seq_len, d_head] (NOT d_head/2), because
        transformers LlamaRotaryEmbedding returns emb.cat((freqs, freqs), dim=-1).
        
        For LLaMA-style models, this uses the model's built-in rotary embedding module.
        For other models, returns (None, None).
        
        :param seq_len: Maximum sequence length for the cache
        :return: (cos, sin) where each has shape [seq_len, d_head], or (None, None)
        """
        model_type = self.model.config.model_type
        device = next(self.model.parameters()).device
        
        if model_type in ['llama', 'mistral', 'qwen2', 'qwen3_5']:
            # LLaMA-style models: model.model.rotary_emb
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'rotary_emb'):
                rotary_emb = self.model.model.rotary_emb
                
                # Create dummy inputs for RoPE computation
                position_ids = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, seq_len]
                dummy_hidden = torch.ones(1, seq_len, 1, device=device, dtype=self.model.dtype)
                
                # Get cos/sin from the rotary embedding module
                # Returns: cos, sin each [1, seq_len, d_head/2]
                cos, sin = rotary_emb(dummy_hidden, position_ids=position_ids)
                
                # Squeeze batch dimension and return
                return cos.squeeze(0), sin.squeeze(0)  # [seq_len, d_head/2]
        
        # Fallback: compute RoPE cache manually (for models without rotary_emb module)
        try:
            d_head = self.model.config.head_dim
            base = getattr(self.model.config, 'rope_theta', 10000.0)
            
            inv_freq = 1.0 / (
                base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float) / d_head)
            )
            t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()
            return cos, sin
        except (AttributeError, KeyError):
            # Model doesn't have head_dim or rope_theta config (e.g., BERT)
            return None, None
    
    @torch.no_grad()
    def get_ffn_weights(self, layer_idx: int):
        """
        Extract obfuscated FFN weights from a specific layer.
        
        This is used by FFN intermediate attacks to manually compute
        FFN intermediate states (after W_gate/W_up, before W_down).
        
        :param layer_idx: Layer index
        :return: dict with 'W_gate', 'W_up', 'W_down' weights and metadata
        """
        from ..utils.cte import get_hidden_layers
        
        layers = get_hidden_layers(self.model)
        target_layer = layers[layer_idx]
        
        model_type = self.model.config.model_type
        
        # Get weight paths based on model type
        if model_type in ['llama', 'mistral', 'qwen2', 'qwen3_5']:
            # LLaMA-style models
            W_gate = target_layer.mlp.gate_proj.weight.data.T  # [d', d_ff]
            W_up = target_layer.mlp.up_proj.weight.data.T      # [d', d_ff]
            W_down = target_layer.mlp.down_proj.weight.data.T  # [d_ff, d']
            
            d_ff = W_gate.shape[1]
        elif model_type == 'bert':
            # BERT has different naming
            W_gate = target_layer.intermediate.dense.weight.data.T  # [d, d_ff]
            W_up = None  # BERT doesn't have separate up_proj
            W_down = target_layer.output.dense.weight.data.T      # [d_ff, d]
            
            d_ff = W_gate.shape[1]
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        return {
            'W_gate': W_gate,
            'W_up': W_up,
            'W_down': W_down,
            'd_ff': d_ff,
        }
    
    