"""Prevent default presentation templates from misdescribing custom experiments."""
DEFAULT_DOCUMENT_PROTOCOL={
    'seed':1337,'channels':24,'depth':5,'max_side':256,'patch_size':40,
    'patches_per_epoch':4096,'batch_size':32,'epochs':40,'learning_rate':0.001,
    'sigmas':[15,25,50],'validation_images':20,'validation_sigma':25,'timing_repeats':3,
}

def validate_document_protocol(cfg):
    changed=[key for key,value in DEFAULT_DOCUMENT_PROTOCOL.items() if cfg.get(key)!=value]
    if changed:
        raise ValueError('The built-in PDF/PPT templates support the default public protocol only. '
                         'Training/evaluation may use custom configurations, but update the document '
                         'templates and this guard before reporting them. Changed: '+', '.join(changed))
