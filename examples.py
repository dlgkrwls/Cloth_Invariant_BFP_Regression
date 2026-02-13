"""
Quick start examples for training and evaluation
"""

# Example 1: Train full model with Darknet53
"""
python train_new.py --config configs/default.yaml
"""

# Example 2: Train with ResNet34
"""
python train_new.py --config configs/resnet34.yaml
"""

# Example 3: Train baseline model
"""
python train_new.py --config configs/baseline.yaml
"""

# Example 4: Run ablation study (no reconstruction)
"""
python train_new.py --config configs/ablation_no_rec.yaml
"""

# Example 5: Run ablation study (no contrastive learning)
"""
python train_new.py --config configs/ablation_no_nce.yaml
"""

# Example 6: Run ablation study (no adversarial training)
"""
python train_new.py --config configs/ablation_no_adv.yaml
"""

# Example 7: Evaluate trained model
"""
python train_new.py --config configs/default.yaml --eval_only --ckpt checkpoints/full/best_model_epoch_50.pth
"""

# Example 8: Resume training from checkpoint
"""
python train_new.py --config configs/default.yaml --resume checkpoints/full/best_model_epoch_50.pth --start_epoch 50
"""

# Example 9: Validate model with detailed metrics
"""
python validate.py --config configs/default.yaml --ckpt checkpoints/full/best_model_epoch_50.pth
"""

# Example 10: Inference on single image
"""
python inference.py --config configs/default.yaml --ckpt checkpoints/full/best_model_epoch_50.pth --image test_image.jpg
"""

# Example 11: Inference on directory of images
"""
python inference.py --config configs/default.yaml --ckpt checkpoints/full/best_model_epoch_50.pth --image_dir test_images/
"""

# Example 12: Override config settings via command line
"""
python train_new.py --config configs/default.yaml --encoder resnet34 --epochs 200 --batch_size 16
"""

# Example 13: Train with custom learning rate
"""
python train_new.py --config configs/default.yaml --base_lr 0.0002
"""

# Example 14: Custom output directory
"""
python train_new.py --config configs/default.yaml --out_dir experiments/my_experiment
"""
