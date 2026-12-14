

model_lookup = {
    'bert': 'bert-base-uncased',
    'roberta': 'roberta-base',
    'llama3-8b': 'meta-llama/Meta-Llama-3-8B-Instruct',
    'llama3.2-3b': 'meta-llama/Llama-3.2-3B-Instruct',
    'qwen2.5-7b': 'Qwen/Qwen2.5-7B-Instruct',
    'mistral': 'mistralai/Mistral-7B-v0.1',
    'qwen3.5-27b': 'Qwen/Qwen3.5-27B',
}

inversion_model_map = {
    'bert': 'InversionMaskedLM',
    'roberta': 'InversionMaskedLM',
    'llama3-8b': 'InversionCausalLM',
    'llama3.2-3b': 'InversionCausalLM',
    'qwen2.5-7b': 'InversionCausalLM',
    'mistral': 'InversionCausalLM',
    'qwen3.5-27b': 'InversionCausalLM'
}

hidden_layers_map = {
    'bert': 'encoder.layer',
    'roberta': 'encoder.layer',
    'llama': 'layers',
    'mistral': 'layers',
    'qwen2': 'layers',
    'qwen3_5': 'layers',
    'qwen3_5_text': 'layers'
}