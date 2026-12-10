from .pignn_v2g_model import PIGNNV2G
from .config import load_config

def create_model(config_path):
    cfg,prov=load_config(config_path); m=cfg['model']
    hp=m['proposed_unapproved_hyperparameters']
    model=PIGNNV2G(input_dim=21,hidden=hp['hidden_dimension'],heads=hp['attention_heads'],layers=hp['graph_layers'],dropout=hp['dropout'])
    return model,prov
