import importlib


DEFENSE_MAPPING = {
    'plain': 'Plain',
    'obfuslm': 'ObfusLM',
    'obfuslmp': 'ObfusLMPlus',
    'santext': 'Santext',
    'custext': 'Custext',
    'sentinellms': 'SentinelLMs',
    'textobfuscator': 'TextObfuscator',
    'dpnr': 'DPNR',
    'dpforward': 'DPForward',
    'datamix': 'Datamix',
    'cape': 'Cape',
}

class AutoDefense:
    _defense_mapping = DEFENSE_MAPPING

    @classmethod
    def from_name(cls, name, *args, **kwargs):
        # `name` might be appended with '-**' to denote an instantiation which we don't need
        name = name.split('-')[0]
        module = importlib.import_module(f'{__package__}.{name}.defense')
        cls_ = getattr(module, cls._defense_mapping[name])
        return cls_(*args, **kwargs)