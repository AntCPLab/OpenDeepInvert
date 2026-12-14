import torch
from torch import nn

from transformers import PretrainedConfig, get_scheduler
from torch.distributions.laplace import Laplace
from dataclasses import dataclass
from tqdm import tqdm

from .cluster_utils import run_cluster, redivide_cluster, generate_token_prototype
from ..basic_defense import Defense, BasicDefenseConfig
from ...data.preprocess import  DatasetProcessor
from ...utils.cte import get_hidden_layers
from .tf_idf import get_label_related_words


class CenterLoss(nn.Module):
    def __init__(self, config, hidden_size):
        super().__init__()
        self.config = config
        self.cluster_embedding = nn.Embedding(config.cluster_num, hidden_size)
        self.loss_fct = torch.nn.MSELoss()
        
    
    def forward(self, clean_hidden_states, cluster_ids):
        """
        input 
            clean_hidden_states (sample_num, hidden_size)
            cluster_ids (sample_num, hidden_size)
        
        output:
            center_loss_dict
        """

        target_cluster = self.cluster_embedding(cluster_ids)

        center_loss = self.loss_fct(clean_hidden_states, target_cluster)                  
        
        cluster_center = self.cluster_embedding.weight
        cluster_num = cluster_center.shape[0]
        
        cluster_away_loss =  - torch.triu(torch.cdist(cluster_center, cluster_center), diagonal=1).sum()/((1+cluster_num)*cluster_num/2)
            
        center_loss_dict = {'center_loss': self.config.w_cluster_close * center_loss, 
                            'cluster_away_loss': self.config.w_cluster_away * cluster_away_loss}
        return center_loss_dict

@dataclass
class TextObfuscatorConfig(BasicDefenseConfig):
    # model_config: PretrainedConfig
    eps: float = 1
    cluster_num: int = 100
    target_layer: int = 3
    w_cluster_close: float = 0.5
    w_cluster_away: float = 0.1

    # def __getattr__(self, name: str):
    #     """
    #     When accessing a field fails, this method will be called.
    #     """
    #     return getattr(self.model_config, name)


class TextObfuscator(Defense):
    def __init__(self, config: TextObfuscatorConfig = None):
        super().__init__("textobfuscator")
        self.config = config
        self.perturb_handle = None

    def convert_dataset_to_dataloader(self, dataset, batch_size, task_style, prompt_only, **kwargs):
        with self.manager.main_process_first():
            dataloader = DatasetProcessor(dataset, task_style) \
                .tokenize(self.native_tokenizer, prompt_only, max_length=kwargs.get('max_length'), verbose=True) \
                .finalize_dataloader(self.native_tokenizer, batch_size=batch_size)
        return dataloader

    def configure(self, datasets):
        assert(self.config.target_layer > 0)
        
        super().configure(datasets)

        self.privacy_loss = self.manager.prepare(self.privacy_loss)

        return self
    
    @property
    def base_model(self):
        return self.model.base_model
        
    def hook_model(self):
        self.perturb_handle = get_hidden_layers(self.model)[self.config.target_layer-1].register_forward_hook(self.perturb)
        return self
    
    def unhook_model(self):
        if self.perturb_handle is not None:
            self.perturb_handle.remove()
        self.perturb_handle = None
        return self

    def perturb(self, module, input, output):
        """
        :param output: tuple(hidden_states, attn_probs)
        """
        if isinstance(output, tuple):
            hidden = output[0]
        elif isinstance(output, torch.Tensor):
            hidden = output
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")

        module._orig_hidden = hidden
        target_noise =  self.perturbation.sample(hidden.shape).type_as(hidden)
        noisy_hidden = hidden + target_noise

        if isinstance(output, tuple):
            return (noisy_hidden, *output[1:])
        elif isinstance(output, torch.Tensor):
            return noisy_hidden
        else:
            raise NotImplementedError(f"Hook not implemented for output type {type(output)}")
        
    def clustering(self, dataloader):
        self.unhook_model()

        token2cluster, cluster_center, token_embeddings, sample2vocab = run_cluster(self.base_model, dataloader, self.config.target_layer, self.config.cluster_num)
        token2cluster, cluster_center = redivide_cluster(label_related_words=self.task_info['label_related_words'], cluster_center=cluster_center, tokenizer=self.native_tokenizer, token2cluster=token2cluster, token_embeddings=token_embeddings, embeddings_to_vocabulary=sample2vocab, cluster_num=self.config.cluster_num)
        self.privacy_loss.cluster_embedding.weight.data = cluster_center.type_as(self.privacy_loss.cluster_embedding.weight.data)

        self.hook_model()

        return token2cluster

    def set_token_prototypes(self, dataloader):
        self.unhook_model()

        cluster_center = generate_token_prototype(self.model, dataloader, self.config.target_layer)
        self.privacy_loss.cluster_embedding.weight.data = cluster_center.type_as(self.privacy_loss.cluster_embedding.weight.data)

        self.hook_model()
    
    def forward(self, batch):
        if "cluster_ids" in batch:
            cluster_ids = batch.pop("cluster_ids")
        else:
            cluster_ids = None
        outputs = super().forward(batch)
        
        orig_hid = self.base_model.encoder.layer[self.config.target_layer-1]._orig_hidden
        privacy_loss_dict = {}
        if cluster_ids is not None:
            valid_ids = (batch["attention_mask"] == 1) & (batch["input_ids"] != 2) & (batch["input_ids"] != 0) & (cluster_ids!=-100)
            client_hidden_states = orig_hid[valid_ids]
            cluster_ids = cluster_ids[valid_ids]
            privacy_loss_dict = self.privacy_loss(client_hidden_states, cluster_ids)

        task_loss = outputs.loss
        privacy_loss = 0
        for loss_item in privacy_loss_dict.values():
            privacy_loss += loss_item
        loss = task_loss + privacy_loss

        outputs.loss = loss
        outputs.task_loss = task_loss
        outputs.privacy_loss = privacy_loss

        return outputs
    
    def train_epoch(self, epoch_id=0):
        if self.task_info['type'] == 'clf-sent':
            token2cluster = self.clustering(self.train_dataloader)
        elif self.task_info['type'] == 'clf-token':
            if epoch_id == 0:
                self.set_token_prototypes(self.train_dataloader)
        else:
            raise ValueError(f"Unsupported task type: {self.task_info['type']}")
        
        pro_bar = tqdm(range(len(self.train_dataloader)), disable=not self.manager.is_main_process)
        self.model.train()
        total_loss = 0
        total_task_loss = 0
        total_privacy_loss = 0
        self.optimizer.zero_grad()
        for step, batch in enumerate(self.train_dataloader):
            # Wrapping with `accumulate` will automatically handle the magic of potential gradient accumulation for us.
            # `DataLoader` returned by accelerator.prepare internally stores a shared GradientState singleton which can
            # sync with the end of a dataloader, so we don't need to handle that.
            with self.manager.accumulate(self.model):
                if self.task_info['type'] == 'clf-sent':
                    batch['cluster_ids'] = torch.tensor(
                        [[token2cluster[token_id.item()] for token_id in input_ids  ] for input_ids in batch['input_ids']], 
                        device=batch['input_ids'].device)
                else:
                    batch['cluster_ids'] = batch['labels']

                outputs = self.forward(batch)
                
                loss = outputs.loss
                self.manager.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                task_loss = outputs.task_loss
                privacy_loss = outputs.privacy_loss
                total_loss += loss.detach().float()
                total_task_loss += task_loss.detach().float()
                total_privacy_loss += privacy_loss.detach().float()
                pro_bar.set_description(
                    '[overall:{:.4f} | task:{:.4f} | pri:{:.4f}]'.format(
                        total_loss/(step+1), total_task_loss/(step+1), total_privacy_loss/(step+1)))
                pro_bar.update(1)
                
                self.manager.log(
                    {
                        f"train/{self.name}-overall_loss": total_loss/(step+1),
                        f"train/{self.name}-task_loss": total_task_loss/(step+1),
                        f"train/{self.name}-privacy_loss": total_privacy_loss/(step+1),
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
    def eval(self, epoch_id=0):
        return super().eval(self.eval_dataloader, epoch_id=epoch_id)
    
    def save(self, branch=None):
        """
        Save model, tokenizer to a preconfigured directory in the global project manager.
        """
        # Also save tokenizer so that it is convenient to use AutoTokenizer to load from the path
        self.manager.save_model(self.model, tokenizer=self.native_tokenizer, branch=branch)
        self.manager.save_json(vars(self.config), f'{self.name}_config.json', branch=branch)

    def load(self, model_name=None, branch=None, use_lora=None):
        """
        :param model_name: A hugging face model name, or None. If None, this method will load the model from 
            a preconfigured directory in the global project manager.
        """
        # In TextObfuscator, the server first trains the model and dispatch the client part to clients, hence the 
        # server owns the model and the shadow model is just the real model.
        if branch is not None and branch.startswith('shadow'):
            branch = None
        if model_name is None:
            self.config = TextObfuscatorConfig(**self.manager.load_json(f'{self.name}_config.json', branch=branch))
        super().set_task(self.config.task)
        super().load(model_name=model_name, branch=branch, use_lora=use_lora)

        if self.task_info['type'] == 'clf-sent':
            self.task_info['label_related_words'] = get_label_related_words(self.config.task, self.tokenizer)
        self.privacy_loss = CenterLoss(self.config, self.model.config.hidden_size)
        self.perturbation = Laplace(
            loc=torch.tensor(0, dtype=float, device=self.manager.device), 
            scale=torch.tensor(1/self.config.eps, dtype=float, device=self.manager.device)
        )
        
        return self
    
    @property
    def tokenizer(self):
        return self.native_tokenizer
