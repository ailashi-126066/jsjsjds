class LoraConfig:
    rank = 32
    alpha = 8
    target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'out_proj']
