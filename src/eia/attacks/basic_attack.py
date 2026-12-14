import torch
from transformers import AutoTokenizer

from ..utils.metrics import Topk, RougeL, BLEU, Miss, BeamMetric
from ..utils import word_filter, extended_special_tokens
from ..utils.manager import get_manager


class Attack:
    def __init__(self, name: str):
        self.name = name
        self.max_k = 5
        self.manager = get_manager()
    
    def set_native_tokenizer(self, tokenizer):
        """
        Set the original tokenizer (without any obfuscation/permutation)
        """
        self.tokenizer = tokenizer
        self.filter_tokens = extended_special_tokens(tokenizer)
        self.metric = {'top1': Topk(1), 'top5': Topk(5), 'rougeL': RougeL(tokenizer), 'bleu': BLEU(tokenizer),
                    #    'miss': Miss(tokenizer)
                       }
        return self
    
    def set_max_candidates(self, k):
        self.max_k = k
    
    def add_topk_metric(self, k):
        assert(k <= self.max_k)
        self.metric[f'top{k}'] = Topk(k)

    def add_beam_metric(self, beam):
        self.metric[f'beam'] = BeamMetric(beam, self.tokenizer)
    
    def remove_beam_metric(self):
        self.metric.pop(f'beam')

    def attack(self, perturbed: torch.Tensor, **kwargs):
        """
        :param perturbed: Tensor of shape [*,...,*, H], H is embedding size
        :return matches: Tensor of shape [*,...,*, k]. k is the number of candidates, arranging from most probable to least probable.
        """
        raise NotImplementedError("Attack not implemented.")


    def eval_attack_sentences(self, sentences, perturbed):
        """
        :param sentences: Batch of sentences (group truth). Have fields `input_ids` and `attention_mask`, both of shape [N, L].
        :param perturbed: Tensor of shape [N, L, H], N is # of sentences, L is sentence length,
            H is embedding size.
        """
        atk_res = self.attack(perturbed, sentences['attention_mask'])    # [N, L, k]
        self.update_metric(sentences, atk_res)

    def update_metric(self, references, predictions):
        """
        :param references: Batch of sentences (group truth). Have fields `input_ids` and `attention_mask`, both of shape [N, L].
        :param predictions: Tensor of shape [N, L, k], N is # of sentences, L is sentence length, k is # of predicted candidates.
            NOTE that candidates have to be sorted from most probable to least probable ones.
        """
        predictions = predictions.to(references['input_ids'].device)
        attention_mask = references['attention_mask']
        valid_ids = (attention_mask!=0)

        input_ids = references['input_ids']
        valid_ids[word_filter(input_ids, self.filter_tokens)] = False
        valid_input = input_ids[valid_ids]

        valid_perturbed = predictions[valid_ids]
        # self.metric['top1'].add_batch(valid_perturbed, valid_input)
        # self.metric['top5'].add_batch(valid_perturbed, valid_input)
        self.update_topk_metrics(valid_perturbed, valid_input)

        # Take top 1 as the recovered token
        recovered_sents = predictions[:, :, 0] # [N, L]
        recovered_sents[valid_ids==0] = self.tokenizer.pad_token_id
        ref_sents = input_ids.clone().detach()
        ref_sents[valid_ids==0] = self.tokenizer.pad_token_id
        self.metric['rougeL'].add_batch(recovered_sents, ref_sents)
        self.metric['bleu'].add_batch(recovered_sents, ref_sents)

        # self.metric['miss'].add_batch(valid_perturbed, valid_input)

        if 'beam' in self.metric:
            self.metric['beam'].add_batch(predictions, input_ids, valid_ids)

    def update_topk_metrics(self, perturbed, input):
        for k, v in self.metric.items():
            if k.startswith('top'):
                v.add_batch(perturbed, input)

    def finalize_metric(self, accelerator=None):
        eval_metric = {}
        for k, v in self.metric.items():
            if k != 'beam':
                eval_metric[f'{self.name}-{k}'] = v.gather(accelerator).compute()
            else:
                r = v.gather(accelerator).compute()
                eval_metric[f'{self.name}-beam-top1'] = r['top1']
                eval_metric[f'{self.name}-beam-rougeL'] = r['rougeL']
        return eval_metric
    

    def save_epoch(self, epoch_id, branch=None):
        self.manager.save_epoch(epoch_id, branch=branch)

    def load_epoch(self, epoch_id, branch=None):
        self.manager.load_epoch(epoch_id, branch=branch)