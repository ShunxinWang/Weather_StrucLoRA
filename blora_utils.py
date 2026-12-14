BLOCKS = {
    'structure_A': ['unet.mid_block.attentions.0'],
    'content': ['unet.up_blocks.0.attentions.0'],
    'style': ['unet.up_blocks.0.attentions.1'],
}


def is_belong_to_blocks(key, blocks):
    return any(g in key for g in blocks)


def filter_lora(state_dict, blocks_):
    return {k: v for k, v in state_dict.items() if is_belong_to_blocks(k, blocks_)}


def scale_lora(state_dict, alpha):
    return {k: v * alpha for k, v in state_dict.items()}
