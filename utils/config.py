"""
Configuration loader for YAML files
"""
import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to YAML config file
    
    Returns:
        Dictionary containing configuration
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def merge_config_with_args(config: Dict[str, Any], args) -> Dict[str, Any]:
    """
    Merge config file with command line arguments
    Command line arguments override config file
    
    Args:
        config: Configuration dictionary from YAML
        args: Argparse namespace
    
    Returns:
        Merged configuration dictionary
    """
    # Command line args take precedence
    for key, value in vars(args).items():
        if value is not None:
            # Navigate nested config structure
            if key in ['encoder', 'pretrained', 'img_size']:
                config['model'][key] = value
            elif key in ['mode']:
                config['experiment'][key] = value
            elif key in ['epochs', 'batch_size', 'num_workers', 'seed']:
                config['training'][key] = value
            elif key in ['base_lr', 'warmup_lr', 'weight_decay', 'grad_clip']:
                config['optimizer'][key] = value
            elif key in ['train_root', 'valid_root', 'naked_code']:
                config['dataset'][key] = value
            elif key in ['out_dir']:
                config['output'][key] = value
            elif key.startswith('lam_'):
                config['loss'][key] = value
    
    return config


def config_to_namespace(config: Dict[str, Any]):
    """Convert nested config dict to flat namespace for backward compatibility"""
    from argparse import Namespace
    
    flat = {}
    
    # Flatten nested structure
    flat['epochs'] = config['training']['epochs']
    flat['warmup_epochs'] = config['training']['warmup_epochs']
    flat['batch_size'] = config['training']['batch_size']
    flat['num_workers'] = config['training']['num_workers']
    flat['seed'] = config['training']['seed']
    flat['start_epoch'] = config['training'].get('start_epoch', 0)
    
    flat['encoder'] = config['model']['encoder']
    flat['pretrained'] = config['model']['pretrained']
    flat['img_size'] = config['model']['img_size']
    
    flat['exp_mode'] = config['experiment']['mode']
    flat['use_camera_adv'] = config['experiment']['use_camera_adv']
    
    flat['base_lr'] = config['optimizer']['base_lr']
    flat['warmup_lr'] = config['optimizer']['warmup_lr']
    flat['weight_decay'] = config['optimizer']['weight_decay']
    flat['grad_clip'] = config['optimizer']['grad_clip']
    
    flat['lam_rec'] = config['loss']['lam_rec']
    flat['lam_align'] = config['loss']['lam_align']
    flat['lam_nce'] = config['loss']['lam_nce']
    flat['lam_bfp'] = config['loss']['lam_bfp']
    flat['lam_bfp_con'] = config['loss']['lam_bfp_con']
    flat['lam_adv'] = config['loss']['lam_adv']
    flat['huber_delta'] = config['loss']['huber_delta']
    flat['nce_temp'] = config['loss']['nce_temp']
    
    flat['grl_lambda'] = config['adversarial']['grl_lambda']
    
    flat['train_root'] = config['dataset']['train_root']
    flat['valid_root'] = config['dataset']['valid_root']
    flat['naked_code'] = config['dataset']['naked_code']
    flat['allowed_views'] = config['dataset']['allowed_views']
    
    flat['out_dir'] = config['output']['out_dir']
    
    flat['eval_only'] = config['evaluation']['eval_only']
    flat['ckpt'] = config['evaluation']['ckpt']
    flat['resume'] = config['evaluation']['resume']
    
    return Namespace(**flat)
