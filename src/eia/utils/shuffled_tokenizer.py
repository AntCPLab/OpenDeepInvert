from transformers import PreTrainedTokenizer
from transformers.utils.generic import to_py_obj
import numpy as np



class ShuffledTokenizer:
    def __init__(self, tokenizer: PreTrainedTokenizer, permutation):
        """
        
        :param permutation: An array whose i-th entry denotes the original 
            token ID that is mapped to the i-th shuffled token.
        """
        self.org_tokenizer = tokenizer
        self.mapping = permutation
        # The reverse mapping whose i-th entry denotes the shuffled token ID that is mapped to
        # the i-th original token.
        self.rev_mapping = np.argsort(self.mapping)

    def __call__(self, *args, **kwargs):
        # [TODO] For now, we force it to return raw python list. Might be able to support others, but need to update 
        # the following way to obtain shuffled ids
        kwargs['return_tensors'] = None

        enc = self.org_tokenizer(*args, **kwargs)
        shuffled_input_ids = [self.rev_mapping[row].tolist() for row in enc['input_ids']]
        enc['original_input_ids'] = enc['input_ids']
        enc['input_ids'] = shuffled_input_ids
        return enc

    def apply_chat_template(self, *args, **kwargs):
        """
        Wrap the original tokenizer's apply_chat_template and shuffle the
        resulting token ids to match the shuffled token space.
        """
        tokenize = kwargs.get('tokenize', True)
        result = self.org_tokenizer.apply_chat_template(*args, **kwargs)
        if tokenize:
            result['original_input_ids'] = result['input_ids']
            ids = result['input_ids']
            # input_ids may be 1D (single conversation) or 2D (batch)
            if isinstance(ids[0], list):
                result['input_ids'] = [self.rev_mapping[row].tolist() for row in ids]
            else:
                result['input_ids'] = self.rev_mapping[ids].tolist()
        return result
    
    def shuffled_to_original(self, shuffled_ids):
        return self.mapping[shuffled_ids]
    
    def original_to_shuffled(self, ids):
        return self.rev_mapping[ids]
    
    def decode(self, token_ids, **kwargs):
        py_token_ids = to_py_obj(token_ids)
        original_token_ids = self.mapping[py_token_ids]
        decoded = self.org_tokenizer.decode(original_token_ids, **kwargs)
        return decoded
    
    @property
    def mask_token_id(self):
        return self.rev_mapping[self.org_tokenizer.mask_token_id]
    
    def __getattr__(self, name: str):
        """
        When accessing a field fails, this method will be called.
        """
        return getattr(self.org_tokenizer, name)