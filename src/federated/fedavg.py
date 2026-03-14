def get_params(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def set_params(model, params):
    model.load_state_dict(params, strict=True)

def fedavg(param_list):
    avg = {}
    for k in param_list[0].keys():
        avg[k] = sum(p[k] for p in param_list) / len(param_list)
    return avg
