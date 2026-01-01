MODEL_CONFIG = {
    'base_channels': 64,
}

TRAIN_CONFIG = {
    'batch_size': 8,
    'epochs': 100,
    'lr': 1e-4,
    'weight_decay': 1e-5,
    'patch_size': 128,
    'num_workers': 4,
}


LOSS_CONFIG = {
    'alpha_int': 1.0,
    'alpha_grad': 10.0,
    'alpha_edge': 1.0,
}

DATASET_CONFIG = {
    'msrs_train_ir': './data/MSRS_train/train/ir',
    'msrs_train_vis': './data/MSRS_train/train/vi',
    'msrs_test_ir': './data/MSRS_train/test/ir',
    'msrs_test_vis': './data/MSRS_train/test/vi',
    'tno_ir': './data/TNO/ir',
    'tno_vis': './data/TNO/vi',
}