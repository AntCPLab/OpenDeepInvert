import torch
from dataclasses import dataclass

from ...utils.cost import L2CostMatrix
from ...utils import word_filter
from ...utils.metrics import Topk, RougeL
from ..basic_attack import Attack
from ...defenses.auto_defense import AutoDefense
from ...defenses.basic_defense import auto_model_class
from ...model_mapping import model_lookup

@dataclass
class KnnConfig:
    base_model_name: str
    defense: str
    target_layer: int
    batch_size: int = 32
    max_length: int = 128

class KnnAttack(Attack):
    """
    In KNN attack, there must be a public word embedding matrix that uniquely maps between a token and an embedding.
    In other words, both this matrix and the token relation is known by the attacker.
    For a perturbed representation, the attacker tries to find `k` nearest neighbors by computing 
    the distances between the representation and all word embeddings. NOTE that the representation does NOT necessarily
    come from the word embedding layer, but can come from any layer. This is how the attack is formulated, under
    the assumption that even after several layers, the word embedding of a token X is still the nearest one to its hidden states.

    Generally speaking, the public word embeddings can always be the pretrained word embeddings, which seems to be the original attack
    setting and is also mentioned in ObfusLM. But if a defended model does NOT includes vocabulary permutation, and the model is known
    by the attacker, then the public word embeddings can also be the fine-tuned word embeddings, which is the case used in the original 
    code of TextObfuscator.
    """
    def __init__(self, config: KnnConfig = None):
        super().__init__('knn')
        self.config = config
        self.original_emb = None

    def configure(self, datasets):
        self.real_defense = (
            AutoDefense
            .from_name(self.config.defense)
            .load()
            .hook_model()
            .set_mode("eval")
            .set_defend_layer(self.config.target_layer, keep_n_layers=self.config.target_layer)
        )
        # self.shadow_defense = (
        #     AutoDefense
        #     .from_name(self.config.defense)
        #     .load(branch='shadow')
        #     .hook_model()
        #     .set_mode("eval")
        #     .set_defend_layer(self.config.target_layer)
        # )
        # self.original_emb = self.shadow_defense.model.get_input_embeddings().weight.detach()
        # After experimenting, using this public word embeddings is much better than using the shadow defense's word embeddings
        # Same Auto* class the defense was loaded with (gen -> CausalLM, clf-* ->
        # Sequence/TokenClassification). `AutoModel` is not a safe substitute: for
        # some configs (Qwen3.5) it resolves to a wrapper whose parameter names
        # differ from the checkpoint, so every tensor is left at its random init
        # and the nearest-neighbour lookup runs against a random table.
        task_type = getattr(self.real_defense, 'task_info', {}).get('type', 'gen')
        self.original_emb = auto_model_class(task_type).from_pretrained(
            model_lookup[self.config.base_model_name]
        ).get_input_embeddings().weight.detach().to(self.manager.device)
        
        self.set_native_tokenizer(self.real_defense.native_tokenizer)

        with self.manager.main_process_first():
            self.eval_dataloader = self.real_defense.convert_dataset_to_dataloader(
                datasets['validation'], self.config.batch_size, self.real_defense.task_info['type'], True, max_length=self.config.max_length
            )
        
        self.eval_dataloader = self.manager.prepare(self.eval_dataloader)

        return self

    def attack(self, perturbed: torch.Tensor, attention_mask=None):
        """
        :param perturbed: Tensor of shape [*,...,*, H], H is embedding size
        :return matches: Tensor of shape [*,...,*, k]
        """
        CostType = L2CostMatrix
        H = perturbed.shape[-1]
        cost = CostType()(perturbed.view(-1, H), self.original_emb) \
            .view(*perturbed.shape[:-1], self.original_emb.shape[0])
        matches = torch.topk(cost, self.max_k, largest=False)
        # res = self.shadow_defense.shuffled_to_original(matches.indices.view(-1)).view(*matches.indices.shape)
        res = matches.indices
        return res
    
    def eval(self):
        for batch in self.eval_dataloader:
            batch['hidden_states'], _ = self.real_defense.defend(batch)[:2]
            batch['sanitized_input_ids'] = batch['input_ids']
            batch['input_ids'] = batch['original_input_ids']

            self.eval_attack_sentences(batch, batch['hidden_states'])

        eval_metric = self.finalize_metric(self.manager)
        return eval_metric
    
    def save(self, branch='knn'):
        self.manager.save_json(vars(self.config), 'knn_config.json', branch=branch)