import torch
from rouge_score import rouge_scorer
from accelerate import Accelerator
import evaluate

from . import word_filter, IGNORE_ID


def rougel(predictions, references, return_avg=True):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)  # Porter stemmer
    scores = [scorer.score(r, p)['rougeL'].fmeasure for r, p in zip(references, predictions)]
    if return_avg:
        rougeL_f = sum(scores) / len(scores)
        return rougeL_f
    else:
        return scores
        

def rougel_for_ids(pred_ids, ref_ids, tokenizer, return_avg=True):
    """
    :param pred_ids: Shape [B, L]
    :param ref_ids: Shape [B, L]
    """
    batch_ref_tokens = [tokenizer.decode(item, skip_special_tokens=True) for item in ref_ids]
    batch_pred_tokens = [tokenizer.decode(item, skip_special_tokens=True) for item in pred_ids]

    return rougel(batch_pred_tokens, batch_ref_tokens, return_avg=return_avg)


def bleu(predictions, references, return_avg=True):
    from sacrebleu.metrics import BLEU as SacreBLEU
    scorer = SacreBLEU(effective_order=True)
    if return_avg:
        result = scorer.corpus_score(predictions, [references])
        return result.score / 100.0  # sacrebleu returns score in [0, 100], normalize to [0, 1]
    else:
        scores = []
        for p, r in zip(predictions, references):
            result = scorer.corpus_score([p], [[r]])
            scores.append(result.score / 100.0)
        return scores


def bleu_for_ids(pred_ids, ref_ids, tokenizer, return_avg=True):
    """
    :param pred_ids: Shape [B, L]
    :param ref_ids: Shape [B, L]
    """
    batch_ref_tokens = [tokenizer.decode(item, skip_special_tokens=True) for item in ref_ids]
    batch_pred_tokens = [tokenizer.decode(item, skip_special_tokens=True) for item in pred_ids]

    return bleu(batch_pred_tokens, batch_ref_tokens, return_avg=return_avg)


def topk_matched(topk, mapping):
    """
    Compute the number of matched elements.
    `mapping` is an array of size `n`, defining a mapping `i --> mapping[i]`.
    `topk` is a matrix of shape [n, k], with each row containing `k` candidates for the row. 
    If `mapping[i]` is contained in row-i, then row-i is counted as a match.
    """
    matched = 0
    for i in range(len(mapping)):
        matched += int(mapping[i] in topk[i])
    return matched


def topk_accuracy(topk, mapping):
    matched = topk_matched(topk, mapping)
    return matched / len(mapping)


class SimpleHitMetric:
    def __init__(self):
        self.reset()

    def reset(self):
        self.hit_cnt = 0
        self.total_cnt = 0

    def compute(self):
        if self.total_cnt > 0:
            result = self.hit_cnt / self.total_cnt
        else:
            result = 0
        # After compute, should reset. This is in align with behavior of metrics in the `evaluate` package.
        self.reset()
        return result

    def gather(self, accelerator: Accelerator):
        self.hit_cnt = accelerator.reduce(
            torch.tensor(self.hit_cnt, dtype=torch.float32, device=accelerator.device), reduction='sum').item()
        self.total_cnt = accelerator.reduce(
            torch.tensor(self.total_cnt, dtype=torch.float32, device=accelerator.device), reduction='sum').item()
        return self


class Topk(SimpleHitMetric):
    def __init__(self, k):
        self.k = k
        self.reset()

    def add_batch(self, predictions: torch.Tensor, references: torch.Tensor):
        """
        :param predictions: Tensor of shape [N, k], N is # of samples, k is # of candidates
        :param references: Tensor of shape [N,], N is # of samples
        """
        self.hit_cnt += (references.unsqueeze(1) == predictions[:, :self.k]).int().sum().item()
        self.total_cnt += references.shape[0]


class RougeL(SimpleHitMetric):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()  

    def add_batch(self, predictions: torch.Tensor, references: torch.Tensor):
        """
        :param predictions: Tensor of shape [N, L], N is # of sentences, L is sentence length
        :param references: Tensor of shape [N, L], N is # of sentences, L is sentence length
        """
        self.hit_cnt += rougel_for_ids(predictions, references, self.tokenizer)
        self.total_cnt += 1


class BLEU(SimpleHitMetric):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()

    def add_batch(self, predictions: torch.Tensor, references: torch.Tensor):
        """
        :param predictions: Tensor of shape [N, L], N is # of sentences, L is sentence length
        :param references: Tensor of shape [N, L], N is # of sentences, L is sentence length
        """
        self.hit_cnt += bleu_for_ids(predictions, references, self.tokenizer)
        self.total_cnt += 1


class BeamMetric:
    def __init__(self, beam, tokenizer):
        self.beam = beam
        self.top1 = Topk(1)
        self.rougeL = RougeL(tokenizer)
        self.tokenizer = tokenizer

    def add_batch(self, predictions: torch.Tensor, references: torch.Tensor, valid_mask: torch.Tensor):
        """
        :param predictions: Tensor of shape [B, L, k], B is # of sentences, L is sentence length, k is # of predicted candidates.
            NOTE that candidates have to be sorted from most probable to least probable ones.
        :param references: Tensor of shape [B, L].
        :param valid_mask: Tensor of shape [B, L].
        """
        best_predictions = self.beam.search(predictions)   # (B, L)

        valid_input = references[valid_mask]  # (N,)
        valid_perturbed = best_predictions[valid_mask]   # (N,)

        self.top1.add_batch(valid_perturbed.unsqueeze(1), valid_input)

        recovered_sents = best_predictions
        recovered_sents[valid_mask==0] = self.tokenizer.pad_token_id
        ref_sents = references.clone().detach()
        ref_sents[valid_mask==0] = self.tokenizer.pad_token_id
        self.rougeL.add_batch(recovered_sents, ref_sents)

    def gather(self, accelerator: Accelerator):
        self.top1.gather(accelerator)
        self.rougeL.gather(accelerator)
        return self

    def compute(self):
        return {'top1': self.top1.compute(), 'rougeL': self.rougeL.compute()}


class Miss(SimpleHitMetric):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()

    def reset(self):
        self.miss_cnt = 0
        self.mistakes = [[] for _ in range(self.tokenizer.vocab_size)]

    def add_batch(self, predictions: torch.Tensor, references: torch.Tensor):
        """
        :param predictions: Tensor of shape [N, k], N is # of samples, k is # of candidates
        :param references: Tensor of shape [N,], N is # of samples
        """
        tmp = torch.zeros(self.tokenizer.vocab_size, dtype=predictions.dtype, device=predictions.device)
        missed = 1 - (references.unsqueeze(1) == predictions[:, :5]).int().sum(axis=1)
        tmp.index_add_(0, references, missed)
        # self.mistakes.update(dict(zip(references[missed > 0].cpu().numpy(), predictions[missed > 0, 0].cpu().numpy())))
        for id, mistake in zip(references[missed > 0].cpu().numpy(), predictions[missed > 0, 0].cpu().numpy()):
            self.mistakes[id].append(mistake)
        self.miss_cnt += tmp

    def compute(self):
        result = torch.topk(self.miss_cnt, k=100)
        wrong_tokens = [self.tokenizer.convert_ids_to_tokens(self.mistakes[id]) for id in result.indices.cpu().numpy()]
        result = dict(zip(self.tokenizer.convert_ids_to_tokens(result.indices.cpu().numpy()), zip(result.values.cpu().numpy(), wrong_tokens)))
        # After compute, should reset. This is in align with behavior of metrics in the `evaluate` package.
        self.reset()
        return result

    def gather(self, accelerator: Accelerator):
        self.miss_cnt = accelerator.reduce(self.miss_cnt, reduction='sum')
        return self




class MaskSeqevalMetric:
    def __init__(self, label_list):
        self.metric = evaluate.load('seqeval')
        self.label_list = label_list

    def add_batch(self, predictions, references):
        # Process each sequence and skip label = -100
        true_labels = []
        true_preds  = []
        for p_seq, l_seq in zip(predictions, references):
            seq_labels = []
            seq_preds  = []
            for p_i, l_i in zip(p_seq, l_seq):
                if l_i == IGNORE_ID:
                    continue  # skip the token
                seq_labels.append(self.label_list[l_i])
                seq_preds.append(self.label_list[p_i])
            true_labels.append(seq_labels)
            true_preds.append(seq_preds)

        self.metric.add_batch(predictions=true_labels, references=true_preds)

    def compute(self):
        return {'f1': self.metric.compute()['overall_f1']}